package telemetry

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// The reports in testdata come from real GPUs; see testdata/README.md.
func parseFile(t *testing.T, name string) ([]GPU, []Process) {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	gpus, procs, err := parseSMI(b)
	if err != nil {
		t.Fatal(err)
	}
	return gpus, procs
}

func want(t *testing.T, name string, got *float64, v float64) {
	t.Helper()
	if got == nil {
		t.Errorf("%s is missing, want %v", name, v)
	} else if *got != v {
		t.Errorf("%s = %v, want %v", name, *got, v)
	}
}

func TestParseDriver595(t *testing.T) {
	gpus, _ := parseFile(t, "rtx-3080-v13.xml")
	if len(gpus) != 1 {
		t.Fatalf("got %d GPUs", len(gpus))
	}
	g := gpus[0]
	want(t, "util", g.UtilPct, 65)
	want(t, "memory used", g.MemoryUsedMiB, 9184)
	want(t, "power", g.PowerW, 139.62)
	want(t, "power limit", g.PowerLimitW, 320)
	want(t, "pcie rx", g.PCIeRxMBps, 14742.33)
	want(t, "pcie width", g.PCIeWidth, 16)
	if g.ECCUncorrectable != nil || g.RowRemapFailed != nil || g.RecoveryAction != "" {
		t.Errorf("N/A must stay unknown: %+v", g)
	}
}

func TestParseOlderDrivers(t *testing.T) {
	gpus, _ := parseFile(t, "tesla-t4.xml")
	want(t, "power", gpus[0].PowerW, 26.78)
	want(t, "power limit", gpus[0].PowerLimitW, 70)

	gpus, procs := parseFile(t, "a10g.xml")
	if !slices.Equal(gpus[0].ClockReasons, []string{"gpu_idle"}) {
		t.Errorf("clock reasons = %v", gpus[0].ClockReasons)
	}
	if r := gpus[0].RowRemapFailed; r == nil || *r {
		t.Errorf("row remap failed = %v, want false", r)
	}
	if len(procs) != 1 || procs[0].PID != 725 || procs[0].Name != "/usr/lib/xorg/Xorg" || procs[0].MIGInstance != "" {
		t.Errorf("processes = %+v", procs)
	}
}

func TestParseMIG(t *testing.T) {
	gpus, _ := parseFile(t, "a100-sxm4-v12.xml")
	if gpus[0].UtilPct != nil || !gpus[0].MIGEnabled {
		t.Errorf("a MIG GPU reports no utilization: %+v", gpus[0])
	}
	if gpus[1].MIGInstance != "3" || gpus[1].UUID != gpus[0].UUID {
		t.Errorf("first instance = %+v", gpus[1])
	}
	want(t, "instance memory", gpus[1].MemoryTotalMiB, 19968)
}

func TestParseHostileProcessName(t *testing.T) {
	_, procs, err := parseSMI([]byte("<nvidia_smi_log><gpu><uuid>u</uuid><processes><process_info><pid>1</pid><process_name>a\xff\x01" +
		strings.Repeat("b", 500) + "</process_name><used_memory>N/A</used_memory></process_info></processes></gpu></nvidia_smi_log>"))
	if err != nil {
		t.Fatal(err)
	}
	if len(procs[0].Name) > 210 || procs[0].MemoryMiB != nil {
		t.Errorf("process = %+v", procs[0])
	}
}

func TestContainerID(t *testing.T) {
	root, id := t.TempDir(), strings.Repeat("ab", 32)
	for pid, content := range map[string]string{
		"1": "0::/kubepods.slice/kubepods-pod1.slice/cri-containerd-" + id + ".scope\n",
		"2": "0::/user.slice/session-1.scope\n",
	} {
		if err := os.MkdirAll(filepath.Join(root, pid), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(root, pid, "cgroup"), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for pid, want := range map[int]string{1: id, 2: "", 3: ""} {
		if got := containerID(root, pid); got != want {
			t.Errorf("pid %d: %q, want %q", pid, got, want)
		}
	}
}
