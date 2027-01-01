package telemetry

import (
	"bytes"
	"context"
	"encoding/xml"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode"
)

// SMI reads the local host's GPUs with nvidia-smi.
type SMI struct {
	Path     string // binary to run
	ProcRoot string // where to look up a process's container
}

const sourceSMI = "nvidia-smi"

// The XML report changed between driver generations: clocks_throttle_reasons
// became clocks_event_reasons, power_readings became gpu_power_readings, and
// power_draw was split into average and instant. All spellings are read.
type smiLog struct {
	GPUs []smiGPU `xml:"gpu"`
}

type smiGPU struct {
	Name       string `xml:"product_name"`
	UUID       string `xml:"uuid"`
	MIGMode    string `xml:"mig_mode>current_mig"`
	MIGDevices []struct {
		Instance string `xml:"gpu_instance_id"`
		Used     string `xml:"fb_memory_usage>used"`
		Total    string `xml:"fb_memory_usage>total"`
	} `xml:"mig_devices>mig_device"`
	Recovery     string     `xml:"gpu_recovery_action"`
	MaxGen       string     `xml:"pci>pci_gpu_link_info>pcie_gen>max_link_gen"`
	Gen          string     `xml:"pci>pci_gpu_link_info>pcie_gen>current_link_gen"`
	MaxWidth     string     `xml:"pci>pci_gpu_link_info>link_widths>max_link_width"`
	Width        string     `xml:"pci>pci_gpu_link_info>link_widths>current_link_width"`
	Tx           string     `xml:"pci>tx_util"`
	Rx           string     `xml:"pci>rx_util"`
	EventReasons smiReasons `xml:"clocks_event_reasons"`
	OldReasons   smiReasons `xml:"clocks_throttle_reasons"`
	MemUsed      string     `xml:"fb_memory_usage>used"`
	MemTotal     string     `xml:"fb_memory_usage>total"`
	Util         string     `xml:"utilization>gpu_util"`
	ECC          struct {
		SRAM   string `xml:"sram_uncorrectable"`
		Parity string `xml:"sram_uncorrectable_parity"`
		SECDED string `xml:"sram_uncorrectable_secded"`
		DRAM   string `xml:"dram_uncorrectable"`
	} `xml:"ecc_errors>volatile"`
	RemapPending string       `xml:"remapped_rows>remapped_row_pending"`
	RemapFailure string       `xml:"remapped_rows>remapped_row_failure"`
	Temp         string       `xml:"temperature>gpu_temp"`
	SlowTemp     string       `xml:"temperature>gpu_temp_slow_threshold"`
	Power        smiPower     `xml:"gpu_power_readings"`
	OldPower     smiPower     `xml:"power_readings"`
	SMClock      string       `xml:"clocks>sm_clock"`
	MaxSMClock   string       `xml:"max_clocks>sm_clock"`
	Processes    []smiProcess `xml:"processes>process_info"`
}

type smiReasons struct {
	Items []struct {
		XMLName xml.Name
		Value   string `xml:",chardata"`
	} `xml:",any"`
}

type smiPower struct {
	Draw     string `xml:"power_draw"`
	Average  string `xml:"average_power_draw"`
	Instant  string `xml:"instant_power_draw"`
	Current  string `xml:"current_power_limit"`
	Enforced string `xml:"enforced_power_limit"`
}

type smiProcess struct {
	Instance string `xml:"gpu_instance_id"`
	PID      int    `xml:"pid"`
	Type     string `xml:"type"`
	Name     string `xml:"process_name"`
	Memory   string `xml:"used_memory"`
}

// Read runs nvidia-smi once.
func (s *SMI) Read(ctx context.Context) ([]GPU, []Process, error) {
	cmd := exec.CommandContext(ctx, s.Path, "-q", "-x")
	cmd.WaitDelay = time.Second
	out, err := cmd.Output()
	if err != nil {
		// nvidia-smi explains driver problems on stdout.
		msg := strings.TrimSpace(string(out))
		var exit *exec.ExitError
		if errors.As(err, &exit) && len(exit.Stderr) > 0 {
			msg = strings.TrimSpace(string(exit.Stderr))
		}
		if ctx.Err() != nil {
			return nil, nil, fmt.Errorf("nvidia-smi did not finish in time; the driver may be hung: %w", ctx.Err())
		}
		return nil, nil, fmt.Errorf("nvidia-smi failed: %w: %s", err, truncate(msg, 300))
	}
	gpus, procs, err := parseSMI(out)
	if err != nil {
		return nil, nil, err
	}
	host, _ := os.Hostname()
	for i := range gpus {
		gpus[i].Node = host
	}
	for i := range procs {
		procs[i].ContainerID = containerID(s.ProcRoot, procs[i].PID)
	}
	return gpus, procs, nil
}

func parseSMI(data []byte) ([]GPU, []Process, error) {
	// Process names are arbitrary bytes, which would otherwise stop the parser.
	data = bytes.Map(func(r rune) rune {
		if unicode.IsControl(r) && r != '\n' && r != '\t' {
			return -1
		}
		return r
	}, bytes.ToValidUTF8(data, []byte("?")))
	var log smiLog
	if err := xml.Unmarshal(data, &log); err != nil {
		return nil, nil, fmt.Errorf("cannot parse nvidia-smi output: %w", err)
	}
	var gpus []GPU
	var procs []Process
	for i, x := range log.GPUs {
		g := GPU{
			Index: strconv.Itoa(i), UUID: x.UUID, Model: x.Name, Sources: []string{sourceSMI},
			MIGEnabled: x.MIGMode == "Enabled",
			UtilPct:    num(x.Util), MemoryUsedMiB: num(x.MemUsed), MemoryTotalMiB: num(x.MemTotal),
			TemperatureC: num(x.Temp), SlowdownTemperatureC: num(x.SlowTemp),
			PowerW:      first(x.Power.Average, x.Power.Draw, x.Power.Instant, x.OldPower.Draw),
			PowerLimitW: first(x.Power.Current, x.OldPower.Enforced),
			SMClockMHz:  num(x.SMClock), MaxSMClockMHz: num(x.MaxSMClock),
			PCIeRxMBps: scaled(x.Rx, 1.0/1000), PCIeTxMBps: scaled(x.Tx, 1.0/1000),
			PCIeGen: num(x.Gen), PCIeMaxGen: num(x.MaxGen),
			PCIeWidth: num(x.Width), PCIeMaxWidth: num(x.MaxWidth),
			RowRemapFailed: yes(x.RemapFailure), RowRemapPending: yes(x.RemapPending),
			ECCUncorrectable: sum(x.ECC.SRAM, x.ECC.Parity, x.ECC.SECDED, x.ECC.DRAM),
		}
		g.MemoryUsedPct = pct(g.MemoryUsedMiB, g.MemoryTotalMiB)
		if x.Recovery != "None" && x.Recovery != "N/A" {
			g.RecoveryAction = x.Recovery
		}
		for _, r := range append(x.EventReasons.Items, x.OldReasons.Items...) {
			if strings.TrimSpace(r.Value) == "Active" {
				name := strings.TrimPrefix(r.XMLName.Local, "clocks_event_reason_")
				g.ClockReasons = append(g.ClockReasons, strings.TrimPrefix(name, "clocks_throttle_reason_"))
			}
		}
		gpus = append(gpus, g)
		for _, m := range x.MIGDevices {
			mi := GPU{Index: g.Index, UUID: g.UUID, Model: g.Model, Sources: []string{sourceSMI},
				MIGInstance: m.Instance, MemoryUsedMiB: num(m.Used), MemoryTotalMiB: num(m.Total)}
			mi.MemoryUsedPct = pct(mi.MemoryUsedMiB, mi.MemoryTotalMiB)
			gpus = append(gpus, mi)
		}
		for _, p := range x.Processes {
			q := Process{PID: p.PID, Name: truncate(p.Name, 200), Type: p.Type, GPUUUID: g.UUID, GPUIndex: g.Index, MemoryMiB: num(p.Memory)}
			if p.Instance != "N/A" {
				q.MIGInstance = p.Instance
			}
			procs = append(procs, q)
		}
	}
	return gpus, procs, nil
}

var containerIDPattern = regexp.MustCompile(`[0-9a-f]{64}`)

// containerID finds the container a process runs in from its cgroup path.
// It returns "" for host processes and on systems without procfs.
func containerID(procRoot string, pid int) string {
	b, err := os.ReadFile(filepath.Join(procRoot, strconv.Itoa(pid), "cgroup"))
	if err != nil {
		return ""
	}
	ids := containerIDPattern.FindAllString(string(b), -1)
	if len(ids) == 0 {
		return ""
	}
	return ids[len(ids)-1]
}

// num reads values such as "65 %", "16x" and "N/A"; the last gives nil.
func num(s string) *float64 { return scaled(s, 1) }

func scaled(s string, by float64) *float64 {
	f := strings.Fields(s)
	if len(f) == 0 {
		return nil
	}
	v, err := strconv.ParseFloat(strings.TrimSuffix(f[0], "x"), 64)
	if err != nil {
		return nil
	}
	return round(v * by)
}

func first(values ...string) *float64 {
	for _, s := range values {
		if v := num(s); v != nil {
			return v
		}
	}
	return nil
}

func sum(values ...string) *float64 {
	var total *float64
	for _, s := range values {
		if v := num(s); v != nil {
			if total == nil {
				total = ptr(0.0)
			}
			*total += *v
		}
	}
	return total
}

func yes(s string) *bool {
	switch strings.TrimSpace(s) {
	case "Yes":
		return ptr(true)
	case "No":
		return ptr(false)
	}
	return nil
}

func truncate(s string, n int) string {
	if r := []rune(s); len(r) > n {
		return string(r[:n]) + "..."
	}
	return s
}
