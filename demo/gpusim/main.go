// Command gpusim imitates a small GPU fleet, so that gpu-mcp-server can be
// tried and tested without NVIDIA hardware. It serves the metrics of two DCGM
// exporters, cAdvisor, vLLM and SGLang. Called as "gpusim -q -x" it prints
// what nvidia-smi would on node-a. All of its numbers are invented.
package main

import (
	"encoding/xml"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"slices"
	"time"
)

type gpu struct {
	index, uuid, namespace, pod string
	util, tensor, dram          float64 // percent
	usedMiB, tempC, powerW      float64
	clockMHz, thermalPct        float64
	xid                         float64
}

const totalMiB, reservedMiB, limitW, maxClockMHz = 81920.0, 869.0, 400.0, 1410.0

var nodeA = []gpu{
	// A chat model that has outgrown its KV cache.
	{"0", "GPU-aaaaaaaa-0000-0000-0000-000000000000", "llm-prod", "vllm-llama-0", 97, 42, 64, 76000, 71, 365, 1380, 0, 0},
	// A training job whose data loaders hit their CPU limit.
	{"1", "GPU-aaaaaaaa-0000-0000-0000-000000000001", "training", "vision-train-0", 22, 12, 9, 41000, 48, 140, 1410, 0, 0},
	// A training job on a GPU with a cooling problem.
	{"2", "GPU-aaaaaaaa-0000-0000-0000-000000000002", "training", "speech-train-0", 98, 51, 44, 60000, 91, 240, 915, 38, 0},
	// A notebook that someone forgot.
	{"3", "GPU-aaaaaaaa-0000-0000-0000-000000000003", "research", "notebook-0", 0, 0, 0, 52000, 33, 62, 210, 0, 0},
}

var nodeB = []gpu{
	// A healthy model server.
	{"0", "GPU-bbbbbbbb-0000-0000-0000-000000000000", "llm-prod", "sglang-qwen-0", 71, 38, 41, 70000, 62, 290, 1395, 0, 0},
	// A free GPU that had a memory error at some point.
	{"1", "GPU-bbbbbbbb-0000-0000-0000-000000000001", "", "", 0, 0, 0, 0, 30, 58, 210, 0, 94},
	// A pod that reserves a GPU and never uses it.
	{"2", "GPU-bbbbbbbb-0000-0000-0000-000000000002", "research", "sandbox-0", 0, 0, 0, 450, 31, 57, 210, 0, 0},
	// A training job that keeps its GPU waiting, for reasons no metric shows.
	{"3", "GPU-bbbbbbbb-0000-0000-0000-000000000003", "training", "tabular-train-0", 31, 9, 11, 22000, 44, 120, 1395, 0, 0},
}

var start = time.Now()

// total is a counter that grows by rate per second.
func total(rate float64) float64 { return rate * time.Since(start).Seconds() }

func main() {
	if slices.Contains(os.Args[1:], "-x") {
		smi(os.Stdout)
		return
	}
	for path, write := range map[string]func(io.Writer){
		"/node-a/metrics":   func(w io.Writer) { dcgm(w, "node-a", nodeA, true) },
		"/node-b/metrics":   func(w io.Writer) { dcgm(w, "node-b", nodeB, false) },
		"/cadvisor/metrics": cadvisor,
		"/vllm/metrics":     vllm,
		"/sglang/metrics":   sglang,
	} {
		http.HandleFunc(path, func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/plain; version=0.0.4")
			write(w)
		})
	}
	log.Print("serving simulated metrics on :9400")
	log.Fatal(http.ListenAndServe(":9400", nil))
}

// dcgm writes DCGM exporter metrics, with the names of version 4.10 or of
// versions before 4.9.
func dcgm(w io.Writer, node string, gpus []gpu, current bool) {
	for _, g := range gpus {
		labels := fmt.Sprintf(`gpu=%q,UUID=%q,device="nvidia%s",modelName="NVIDIA A100-SXM4-80GB",Hostname=%q`, g.index, g.uuid, g.index, node)
		if g.pod != "" {
			labels += fmt.Sprintf(`,namespace=%q,pod=%q,container="main"`, g.namespace, g.pod)
		}
		free := totalMiB - reservedMiB - g.usedMiB
		type sample struct {
			name  string
			value float64
		}
		samples := []sample{
			{"DCGM_FI_DEV_GPU_UTIL", g.util}, {"DCGM_FI_PROF_GR_ENGINE_ACTIVE", g.util / 100},
			{"DCGM_FI_PROF_PIPE_TENSOR_ACTIVE", g.tensor / 100}, {"DCGM_FI_PROF_DRAM_ACTIVE", g.dram / 100},
			{"DCGM_FI_DEV_FB_USED", g.usedMiB}, {"DCGM_FI_DEV_FB_FREE", free}, {"DCGM_FI_DEV_FB_RESERVED", reservedMiB},
			{"DCGM_FI_DEV_GPU_TEMP", g.tempC}, {"DCGM_FI_DEV_POWER_USAGE", g.powerW}, {"DCGM_FI_DEV_SM_CLOCK", g.clockMHz},
			{"DCGM_FI_PROF_PCIE_RX_BYTES", 9e8}, {"DCGM_FI_PROF_PCIE_TX_BYTES", 2e8},
			{"DCGM_FI_DEV_XID_ERRORS", g.xid}, {"DCGM_FI_DEV_ROW_REMAP_FAILURE", 0},
			{"DCGM_FI_DEV_PCIE_LINK_GEN", 4}, {"DCGM_FI_DEV_PCIE_MAX_LINK_GEN", 4}, {"DCGM_FI_DEV_PCIE_LINK_WIDTH", 16}, {"DCGM_FI_DEV_PCIE_MAX_LINK_WIDTH", 16},
		}
		if current {
			samples = []sample{
				{"DCGM_FI_DEV_GPU_UTIL_RATIO", g.util / 100}, {"DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO", g.util / 100},
				{"DCGM_FI_PROF_TENSOR_UTIL_RATIO", g.tensor / 100}, {"DCGM_FI_PROF_DRAM_UTIL_RATIO", g.dram / 100},
				{"DCGM_FI_DEV_FB_USED_BYTES", g.usedMiB * 1048576}, {"DCGM_FI_DEV_FB_FREE_BYTES", free * 1048576}, {"DCGM_FI_DEV_FB_RESERVED_BYTES", reservedMiB * 1048576},
				{"DCGM_FI_DEV_GPU_TEMP_CELSIUS", g.tempC}, {"DCGM_FI_DEV_BOARD_POWER_WATTS", g.powerW}, {"DCGM_FI_DEV_BOARD_POWER_LIMIT_ENFORCED_WATTS", limitW},
				{"DCGM_FI_DEV_SM_CLOCK_HERTZ", g.clockMHz * 1e6}, {"DCGM_FI_DEV_SM_MAX_CLOCK_HERTZ", maxClockMHz * 1e6},
				{"DCGM_FI_DEV_GPU_THERMAL_THROTTLE_SECONDS_TOTAL", total(g.thermalPct / 100)}, {"DCGM_FI_DEV_GPU_POWER_THROTTLE_SECONDS_TOTAL", 0},
				{"DCGM_FI_PROF_PCIE_RX_BYTES_PER_SECOND", 9e8}, {"DCGM_FI_PROF_PCIE_TX_BYTES_PER_SECOND", 2e8},
				{"DCGM_FI_DEV_XID_ERROR", g.xid}, {"DCGM_FI_DEV_ROW_REMAP_FAILED", 0},
			}
		}
		for _, s := range samples {
			fmt.Fprintf(w, "%s{%s} %g\n", s.name, labels, s.value)
		}
	}
}

func cadvisor(w io.Writer) {
	for _, c := range []struct {
		namespace, pod                         string
		cpu, limit, throttled, memGiB, memLimG float64
	}{
		{"llm-prod", "vllm-llama-0", 2.1, 8, 0, 21, 64},
		{"training", "vision-train-0", 3.95, 4, 0.62, 19, 32},
		{"training", "speech-train-0", 5.2, 16, 0, 24, 64},
		{"research", "notebook-0", 0.01, 0, 0, 6, 0},
		{"llm-prod", "sglang-qwen-0", 1.8, 8, 0, 18, 64},
		{"research", "sandbox-0", 0.02, 2, 0, 1, 8},
		{"training", "tabular-train-0", 1.1, 16, 0, 12, 64},
		{"web", "frontend-0", 0.2, 1, 0, 0.3, 1}, // uses no GPU
	} {
		labels := fmt.Sprintf(`namespace=%q,pod=%q,container="main",name="k8s_%s",image="example/app:1",id="/kubepods/%s"`, c.namespace, c.pod, c.pod, c.pod)
		put := func(name string, v float64) { fmt.Fprintf(w, "%s{%s} %g\n", name, labels, v) }
		put("container_cpu_usage_seconds_total", total(c.cpu))
		if c.limit > 0 {
			put("container_spec_cpu_quota", c.limit*100000)
			put("container_cpu_cfs_periods_total", total(10))
			put("container_cpu_cfs_throttled_periods_total", total(10*c.throttled))
		}
		put("container_spec_cpu_period", 100000)
		put("container_memory_working_set_bytes", c.memGiB*(1<<30))
		put("container_spec_memory_limit_bytes", c.memLimG*(1<<30))
		put("container_oom_events_total", 0)
		put("container_fs_reads_bytes_total", total(5e6))
		// The pod's sandbox, which must not show up as a container.
		fmt.Fprintf(w, "container_memory_working_set_bytes{namespace=%q,pod=%q,image=\"registry.k8s.io/pause:3.10\",id=\"/kubepods/%s/pause\"} 300000\n", c.namespace, c.pod, c.pod)
	}
}

func histogram(w io.Writer, name, labels string, perSecond, seconds float64) {
	n := float64(int(total(perSecond)))
	for _, le := range []float64{0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 40, 80} {
		count := 0.0
		if le >= seconds {
			count = n
		} else if le >= seconds/4 {
			count = float64(int(n / 2))
		}
		fmt.Fprintf(w, "%s_bucket{%s,le=\"%g\"} %g\n", name, labels, le, count)
	}
	fmt.Fprintf(w, "%s_bucket{%s,le=\"+Inf\"} %g\n%s_sum{%s} %g\n%s_count{%s} %g\n", name, labels, n, name, labels, n*seconds/2, name, labels, n)
}

func vllm(w io.Writer) {
	const l = `model_name="meta-llama/Llama-3.1-70B-Instruct",engine="0"`
	for name, v := range map[string]float64{
		"num_requests_running": 48, "num_requests_waiting": 17, "kv_cache_usage_perc": 0.985,
		"num_preemptions_total": total(0.4), "request_success_total": total(3), "prompt_tokens_total": total(5200), "generation_tokens_total": total(1100),
	} {
		fmt.Fprintf(w, "vllm:%s{%s} %g\n", name, l, v)
	}
	histogram(w, "vllm:time_to_first_token_seconds", l, 3, 9)
	histogram(w, "vllm:inter_token_latency_seconds", l, 1100, 0.09)
	histogram(w, "vllm:request_queue_time_seconds", l, 3, 7)
	histogram(w, "vllm:e2e_request_latency_seconds", l, 3, 38)
}

func sglang(w io.Writer) {
	const l = `model_name="Qwen/Qwen3-32B",engine_type="unified"`
	for name, v := range map[string]float64{"num_running_reqs": 12, "num_queue_reqs": 0} {
		// The total, and the same requests again by priority.
		fmt.Fprintf(w, "sglang:%s{%s,priority=\"\"} %g\nsglang:%s{%s,priority=\"1\"} %g\n", name, l, v, name, l, v)
	}
	fmt.Fprintf(w, "sglang:token_usage{%s} 0.44\n", l)
	fmt.Fprintf(w, "sglang:num_requests_total{%s} %g\nsglang:prompt_tokens_total{%s} %g\nsglang:generation_tokens_total{%s} %g\n", l, total(4), l, total(3100), l, total(1500))
	histogram(w, "sglang:time_to_first_token_seconds", l, 4, 0.4)
	histogram(w, "sglang:inter_token_latency_seconds", l, 1500, 0.025)
	histogram(w, "sglang:e2e_request_latency_seconds", l, 4, 10)
}

func smi(w io.Writer) {
	fmt.Fprintln(w, `<?xml version="1.0" ?>`+"\n"+`<!DOCTYPE nvidia_smi_log SYSTEM "nvsmi_device_v13.dtd">`+"\n<nvidia_smi_log>")
	for i, g := range nodeA {
		thermal := "Not Active"
		if g.thermalPct > 0 {
			thermal = "Active"
		}
		fmt.Fprintf(w, `<gpu id="00000000:0%d:00.0">
<product_name>NVIDIA A100-SXM4-80GB</product_name><uuid>%s</uuid>
<mig_mode><current_mig>Disabled</current_mig></mig_mode><gpu_recovery_action>None</gpu_recovery_action>
<pci><pci_gpu_link_info>
<pcie_gen><max_link_gen>4</max_link_gen><current_link_gen>4</current_link_gen></pcie_gen>
<link_widths><max_link_width>16x</max_link_width><current_link_width>16x</current_link_width></link_widths>
</pci_gpu_link_info><tx_util>200000 KB/s</tx_util><rx_util>900000 KB/s</rx_util></pci>
<clocks_event_reasons><clocks_event_reason_hw_thermal_slowdown>%s</clocks_event_reason_hw_thermal_slowdown></clocks_event_reasons>
<fb_memory_usage><total>%.0f MiB</total><reserved>%.0f MiB</reserved><used>%.0f MiB</used></fb_memory_usage>
<utilization><gpu_util>%.0f %%</gpu_util></utilization>
<ecc_errors><volatile><sram_uncorrectable_parity>0</sram_uncorrectable_parity><dram_uncorrectable>0</dram_uncorrectable></volatile></ecc_errors>
<remapped_rows><remapped_row_pending>No</remapped_row_pending><remapped_row_failure>No</remapped_row_failure></remapped_rows>
<temperature><gpu_temp>%.0f C</gpu_temp><gpu_temp_slow_threshold>89 C</gpu_temp_slow_threshold></temperature>
<gpu_power_readings><average_power_draw>%.2f W</average_power_draw><current_power_limit>%.2f W</current_power_limit></gpu_power_readings>
<clocks><sm_clock>%.0f MHz</sm_clock></clocks><max_clocks><sm_clock>%.0f MHz</sm_clock></max_clocks>
<processes><process_info><gpu_instance_id>N/A</gpu_instance_id><pid>%d</pid><type>C</type><process_name>`,
			i+1, g.uuid, thermal, totalMiB, reservedMiB, g.usedMiB, g.util, g.tempC, g.powerW, limitW, g.clockMHz, maxClockMHz, 4000000+i)
		_ = xml.EscapeText(w, []byte("python3 ("+g.pod+")"))
		fmt.Fprintf(w, "</process_name><used_memory>%.0f MiB</used_memory></process_info></processes>\n</gpu>\n", g.usedMiB-500)
	}
	fmt.Fprintln(w, "</nvidia_smi_log>")
}
