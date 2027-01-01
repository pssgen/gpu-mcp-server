package diagnose

import (
	"slices"
	"strings"
	"testing"

	"github.com/pssgen/gpu-mcp-server/internal/telemetry"
)

func f(v float64) *float64 { return &v }

var ref = telemetry.ContainerRef{Namespace: "ns", Pod: "p", Container: "c"}

func TestRules(t *testing.T) {
	type snap = telemetry.Snapshot
	type gpu = telemetry.GPU
	type srv = telemetry.ModelServer
	one := func(g gpu) snap {
		g.UUID, g.Containers = "u", []telemetry.ContainerRef{ref}
		return snap{GPUs: []gpu{g}}
	}
	with := func(s snap, server srv) snap {
		server.GPUs = []string{"u"}
		s.Servers = []srv{server}
		return s
	}
	box := func(s snap, c telemetry.Container) snap {
		c.ContainerRef, c.GPUs = ref, []string{"u"}
		s.Containers = []telemetry.Container{c}
		return s
	}
	yes := true
	for name, tc := range map[string]struct {
		s    snap
		want string // finding IDs, in order
	}{
		"healthy":           {one(gpu{UtilPct: f(80), MemoryUsedPct: f(60), TensorActive: f(40), DRAMActive: f(40)}), ""},
		"no data":           {one(gpu{}), ""},
		"idle":              {one(gpu{UtilPct: f(0), MemoryUsedPct: f(60)}), "idle_allocation"},
		"reserved, unused":  {one(gpu{UtilPct: f(0), MemoryUsedPct: f(1)}), "idle_allocation"},
		"free":              {snap{GPUs: []gpu{{UUID: "u", UtilPct: f(0), MemoryUsedPct: f(1)}}}, ""},
		"desktop only":      {snap{GPUs: []gpu{{UUID: "u", UtilPct: f(0), MemoryUsedPct: f(1)}}, Processes: []telemetry.Process{{GPUUUID: "u", Type: "G"}}}, ""},
		"idle process":      {snap{GPUs: []gpu{{UUID: "u", UtilPct: f(0), MemoryUsedPct: f(1)}}, Processes: []telemetry.Process{{GPUUUID: "u", Type: "C"}}}, "idle_allocation"},
		"underused":         {one(gpu{UtilPct: f(30), MemoryUsedPct: f(60)}), "gpu_underused"},
		"underused, free":   {snap{GPUs: []gpu{{UUID: "u", UtilPct: f(30), MemoryUsedPct: f(1)}}}, "gpu_underused"},
		"underused, low":    {one(gpu{UtilPct: f(6)}), "gpu_underused"},
		"half used":         {one(gpu{UtilPct: f(50)}), ""},
		"light traffic":     {with(one(gpu{UtilPct: f(30)}), srv{Running: f(1), Waiting: f(0)}), "light_load"},
		"idle, util absent": {one(gpu{MemoryUsedPct: f(60)}), ""},
		"idle but serving":  {with(one(gpu{UtilPct: f(2), MemoryUsedPct: f(90)}), srv{Running: f(1)}), "light_load"},
		"server unused":     {with(one(gpu{UtilPct: f(0), MemoryUsedPct: f(90)}), srv{Running: f(0), Waiting: f(0)}), "idle_allocation"},
		"memory full":       {one(gpu{UtilPct: f(80), MemoryUsedPct: f(98)}), "gpu_memory_full"},
		"reserved by vLLM":  {with(one(gpu{UtilPct: f(80), MemoryUsedPct: f(98)}), srv{Running: f(5), Waiting: f(0)}), ""},
		"kv cache":          {with(one(gpu{UtilPct: f(97)}), srv{Waiting: f(9), KVCachePct: f(99)}), "kv_cache_exhausted"},
		"kv full, no queue": {with(one(gpu{UtilPct: f(97)}), srv{Waiting: f(0), KVCachePct: f(99)}), ""},
		"compute":           {with(one(gpu{UtilPct: f(97), TensorActive: f(60), DRAMActive: f(50)}), srv{Waiting: f(9), KVCachePct: f(50)}), "compute_saturated"},
		"queue, util only":  {with(one(gpu{UtilPct: f(97)}), srv{Waiting: f(9), KVCachePct: f(50)}), "requests_queued"},
		"queue, low limit":  {with(one(gpu{UtilPct: f(99), TensorActive: f(12), DRAMActive: f(25)}), srv{Running: f(4), Waiting: f(9), KVCachePct: f(10)}), "requests_queued"},
		"queue, GPU free":   {with(one(gpu{UtilPct: f(30)}), srv{Waiting: f(9), KVCachePct: f(50)}), "queue_without_gpu_load"},
		"unlinked queue":    {snap{GPUs: []gpu{{UUID: "x", UtilPct: f(99)}}, Servers: []srv{{Waiting: f(9)}}}, "requests_queued"},
		"cpu starved":       {box(one(gpu{UtilPct: f(20)}), telemetry.Container{CPUThrottledPct: f(60)}), "cpu_starvation"},
		"cpu busy":          {box(one(gpu{UtilPct: f(80)}), telemetry.Container{CPULimitPct: f(99)}), "cpu_saturated"},
		"oom":               {box(one(gpu{UtilPct: f(80)}), telemetry.Container{OOMKills: f(1), MemoryLimitPct: f(99)}), "host_oom_kill"},
		"thermal":           {one(gpu{UtilPct: f(95), ClockReasons: []string{"hw_slowdown", "hw_thermal_slowdown"}}), "thermal_throttling"},
		"thermal over time": {one(gpu{UtilPct: f(95), ThermalThrottlePct: f(30)}), "thermal_throttling"},
		"power brake":       {one(gpu{UtilPct: f(95), ClockReasons: []string{"hw_slowdown", "hw_power_brake_slowdown"}}), "power_brake"},
		"power":             {one(gpu{UtilPct: f(95), ClockReasons: []string{"sw_power_cap"}}), "power_limited"},
		"power, idle":       {one(gpu{UtilPct: f(0), ClockReasons: []string{"sw_power_cap"}}), "idle_allocation"},
		"bandwidth":         {one(gpu{UtilPct: f(99), DRAMActive: f(75), TensorActive: f(20)}), "memory_bandwidth_bound"},
		"fake utilization":  {one(gpu{UtilPct: f(99), DRAMActive: f(3), TensorActive: f(1)}), "misleading_utilization"},
		"pcie idle gen":     {one(gpu{UtilPct: f(0), PCIeGen: f(1), PCIeMaxGen: f(4), PCIeWidth: f(16), PCIeMaxWidth: f(16)}), "idle_allocation"},
		"pcie narrow":       {one(gpu{UtilPct: f(0), PCIeGen: f(1), PCIeMaxGen: f(4), PCIeWidth: f(8), PCIeMaxWidth: f(16)}), "pcie_degraded idle_allocation"},
		"pcie full":         {one(gpu{UtilPct: f(60), PCIeGen: f(4), PCIeWidth: f(16), PCIeRxMBps: f(28000)}), "pcie_saturated"},
		"application xid":   {one(gpu{UtilPct: f(60), LastXID: f(31)}), "xid_error"},
		"ranking":           {one(gpu{UtilPct: f(99), DRAMActive: f(75), ThermalThrottlePct: f(30), LastXID: f(79), RowRemapFailed: &yes}), "gpu_memory_defect thermal_throttling xid_hardware memory_bandwidth_bound"},
		"mig parent":        {one(gpu{MIGEnabled: true, MemoryUsedPct: f(99)}), ""},
		"mig instance":      {one(gpu{MIGInstance: "3", EngineActive: f(0), MemoryUsedPct: f(60)}), "idle_allocation"},
		"straggler": {snap{GPUs: []gpu{{UUID: "a", UtilPct: f(95), Containers: []telemetry.ContainerRef{ref}},
			{UUID: "b", UtilPct: f(10), Containers: []telemetry.ContainerRef{ref}}}}, "gpu_imbalance"},
	} {
		t.Run(name, func(t *testing.T) {
			var ids []string
			for _, x := range Analyze(&tc.s).Findings {
				ids = append(ids, x.ID)
				if len(x.Evidence) == 0 || x.Recommendation == "" || x.Subject == "" {
					t.Errorf("incomplete finding: %+v", x)
				}
			}
			if got := strings.Join(ids, " "); got != tc.want {
				t.Errorf("got %q, want %q", got, tc.want)
			}
		})
	}
}

func TestSeverityAndConfidence(t *testing.T) {
	busy := telemetry.GPU{UUID: "u", UtilPct: f(99), TensorActive: f(60), DRAMActive: f(60)}
	queue := telemetry.ModelServer{GPUs: []string{"u"}, Waiting: f(9), KVCachePct: f(50)}
	xid := func(code float64) telemetry.Snapshot {
		return telemetry.Snapshot{GPUs: []telemetry.GPU{{UUID: "u", UtilPct: f(60), LastXID: f(code)}}}
	}
	for name, tc := range map[string]struct {
		s                telemetry.Snapshot
		sev              Severity
		not, mustMention string
	}{
		"a full GPU cannot be told from a low limit": {telemetry.Snapshot{GPUs: []telemetry.GPU{busy}, Servers: []telemetry.ModelServer{queue}}, Warning, "high", "max-num-seqs"},
		"row remap needs a reset":                    {xid(63), Warning, "high", "eset"},
		"contained error needs an app restart":       {xid(94), Warning, "high", "estart"},
		"undated bus error is not critical":          {xid(79), Warning, "high", "kernel log"},
	} {
		got := Analyze(&tc.s).Findings
		if len(got) != 1 || got[0].Severity != tc.sev || got[0].Confidence == tc.not || !strings.Contains(got[0].Recommendation, tc.mustMention) || strings.Contains(got[0].Recommendation, "Replace") {
			t.Errorf("%s: %+v", name, got)
		}
	}
}

func TestRecentXID(t *testing.T) {
	yes := true
	for code, sev := range map[float64]Severity{79: Critical, 95: Critical, 63: Warning, 94: Warning} {
		got := Analyze(&telemetry.Snapshot{GPUs: []telemetry.GPU{{UUID: "u", UtilPct: f(60), LastXID: f(code), XIDChanged: &yes}}}).Findings
		if len(got) != 1 || got[0].Severity != sev || got[0].Confidence != "high" {
			t.Errorf("XID %v: %+v", code, got)
		}
	}
}

func TestMissingDataIsNotHealthy(t *testing.T) {
	r := Analyze(&telemetry.Snapshot{GPUs: []telemetry.GPU{{UUID: "u"}}})
	if !strings.Contains(r.Verdict, "lacked data") || !slices.ContainsFunc(r.NotEvaluated, func(s string) bool { return strings.Contains(s, "no utilization") }) {
		t.Errorf("report = %+v", r)
	}
	if r := Analyze(&telemetry.Snapshot{}); r.Verdict != "No GPU matches the filter." {
		t.Errorf("verdict = %q", r.Verdict)
	}
}

func TestWriteText(t *testing.T) {
	var b strings.Builder
	Analyze(&telemetry.Snapshot{GPUs: []telemetry.GPU{{Index: "0", Node: "n", UUID: "u", UtilPct: f(95), ThermalThrottlePct: f(30), LastXID: f(79)}}}).WriteText(&b, 1, []string{"a gap"})
	for _, want := range []string{"2 problems on 1 GPU\n", "WARNING   GPU 0 on n\n", "GPU 0 on n (low confidence)", "30%", "Not checked", "a gap"} {
		if !strings.Contains(b.String(), want) {
			t.Errorf("missing %q in:\n%s", want, b.String())
		}
	}
}
