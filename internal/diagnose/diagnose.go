// Package diagnose finds GPU bottlenecks with fixed rules. It does no I/O,
// so the same snapshot always gives the same findings.
package diagnose

import (
	"cmp"
	"fmt"
	"slices"
	"strings"

	"github.com/pssgen/gpu-mcp-server/internal/telemetry"
)

// Thresholds are in percent unless the name says otherwise.
const (
	busyHigh         = 90.0
	busyLow          = 50.0
	busyIdle         = 5.0
	idleMemory       = 20.0
	memoryFull       = 95.0
	kvCacheFull      = 90.0
	tensorLow        = 10.0
	tensorHigh       = 50.0
	dramLow          = 20.0
	dramHigh         = 70.0 // about 80 is the most real workloads reach
	cpuSaturated     = 90.0
	cpuThrottled     = 25.0
	hostMemoryFull   = 90.0
	throttledTime    = 5.0
	clockReduced     = 80.0
	pcieSaturated    = 75.0
	imbalance        = 40.0
	waitingRequests  = 1.0
	minimumImbalance = 2 // GPUs
)

// Severity orders findings. Info describes a state that may be intended.
type Severity string

const (
	Critical Severity = "critical"
	Warning  Severity = "warning"
	Info     Severity = "info"
)

// Finding is one detected condition.
type Finding struct {
	ID             string   `json:"id"`
	Severity       Severity `json:"severity"`
	Confidence     string   `json:"confidence" jsonschema:"high, medium or low"`
	Subject        string   `json:"subject" jsonschema:"the GPU, container or endpoint concerned"`
	Summary        string   `json:"summary"`
	Evidence       []string `json:"evidence"`
	Recommendation string   `json:"recommendation"`
}

// Report is the result of Analyze.
type Report struct {
	Verdict      string    `json:"verdict"`
	Findings     []Finding `json:"findings" jsonschema:"most severe first"`
	NotEvaluated []string  `json:"not_evaluated,omitempty" jsonschema:"conditions that could not be checked because their data is missing; do not report these as healthy"`
}

// Analyze applies every rule to s.
func Analyze(s *telemetry.Snapshot) Report {
	a := &analysis{s: s, explained: map[string]bool{}}
	for i := range s.Servers {
		a.server(&s.Servers[i])
	}
	for i := range s.Containers {
		a.container(&s.Containers[i])
	}
	a.balance()
	// Last, because the rules above may explain why a GPU has little to do.
	for i := range s.GPUs {
		a.gpu(&s.GPUs[i])
	}

	rank := func(f Finding) int {
		return slices.Index([]Severity{Critical, Warning, Info}, f.Severity)*10 + slices.Index([]string{"high", "medium", "low"}, f.Confidence)
	}
	slices.SortStableFunc(a.findings, func(x, y Finding) int { return cmp.Compare(rank(x), rank(y)) })
	r := Report{Findings: a.findings, NotEvaluated: a.missing()}
	problems := 0
	for _, f := range r.Findings {
		if f.Severity != Info {
			problems++
		}
	}
	switch {
	case len(s.GPUs) == 0:
		r.Verdict = "No GPU matches the filter."
	case problems > 0:
		r.Verdict = fmt.Sprintf("%d problem(s) across %d GPU(s). Most important: %s: %s", problems, len(s.GPUs), r.Findings[0].Subject, r.Findings[0].Summary)
	case len(r.NotEvaluated) > 0:
		r.Verdict = fmt.Sprintf("No problem found on %d GPU(s), but some checks lacked data.", len(s.GPUs))
	default:
		r.Verdict = fmt.Sprintf("No problem found on %d GPU(s).", len(s.GPUs))
	}
	return r
}

type analysis struct {
	s         *telemetry.Snapshot
	findings  []Finding
	explained map[string]bool // GPUs, by UUID, whose low load has a finding
}

func (a *analysis) add(id string, sev Severity, confidence, subject, summary, recommendation string, evidence ...string) {
	evidence = slices.DeleteFunc(evidence, func(e string) bool { return e == "" })
	a.findings = append(a.findings, Finding{id, sev, confidence, subject, summary, evidence, recommendation})
}

// has reports whether v is known and at least limit.
func has(v *float64, limit float64) bool { return v != nil && *v >= limit }

// below reports whether v is known and under limit.
func below(v *float64, limit float64) bool { return v != nil && *v < limit }

// show formats a known value as evidence and is empty otherwise.
func show(name string, v *float64, unit string) string {
	if v == nil {
		return ""
	}
	return fmt.Sprintf("%s %.4g%s", name, *v, unit)
}

func (a *analysis) gpu(g *telemetry.GPU) {
	busy := g.Busy()
	name := g.Name()
	a.hardware(g)
	a.clocks(g, busy)
	a.pcie(g, busy)

	var servers []*telemetry.ModelServer
	for i := range a.s.Servers {
		if slices.Contains(a.s.Servers[i].GPUs, g.UUID) {
			servers = append(servers, &a.s.Servers[i])
		}
	}
	serving := slices.ContainsFunc(servers, func(s *telemetry.ModelServer) bool { return has(s.Running, 0.1) || has(s.Waiting, 0.1) })
	// A MIG parent's memory and activity belong to its instances.
	if g.MIGEnabled {
		return
	}
	a.load(g, busy, serving)
	// Inference engines reserve most memory up front, so only the KV cache
	// says whether they are short of it.
	if has(g.MemoryUsedPct, memoryFull) && len(servers) == 0 {
		a.add("gpu_memory_full", Warning, "medium", name, "GPU memory is nearly exhausted, so new allocations may fail.",
			"Reduce batch size, sequence length or the number of processes sharing the GPU. Ignore this if the process reserves memory in advance on purpose, as vLLM and JAX do.",
			show("memory used", g.MemoryUsedPct, "%"), users(g))
	}
	if has(busy, busyHigh) {
		switch {
		case below(g.TensorActive, tensorLow) && below(g.DRAMActive, dramLow):
			a.add("misleading_utilization", Info, "medium", name, "The GPU looks busy but does little math: utilization only says that some kernel is running.",
				"Look for tiny batches, many small kernels, or synchronization and communication waits. Profile the workload with Nsight Systems or the PyTorch profiler.",
				show("utilization", busy, "%"), show("tensor cores active", g.TensorActive, "%"), show("memory interface active", g.DRAMActive, "%"))
		case has(g.DRAMActive, dramHigh):
			a.add("memory_bandwidth_bound", Info, "medium", name, "The workload is limited by GPU memory bandwidth, not compute.",
				"This is normal for LLM decoding. Larger batches, quantization or a GPU with more memory bandwidth raise throughput; a higher clock does not.",
				show("memory interface active", g.DRAMActive, "%"), show("tensor cores active", g.TensorActive, "%"))
		}
	}
}

// load looks for GPUs that are held but do little.
func (a *analysis) load(g *telemetry.GPU, busy *float64, serving bool) {
	if busy == nil || *busy >= busyLow || a.explained[g.UUID] {
		return
	}
	// A container reserves the GPU even if it never touches its memory.
	held := has(g.MemoryUsedPct, idleMemory) || len(g.Containers) > 0 || slices.ContainsFunc(a.s.Processes, func(p telemetry.Process) bool {
		return p.GPUUUID == g.UUID && p.MIGInstance == g.MIGInstance && strings.Contains(p.Type, "C")
	})
	evidence := []string{show("utilization", busy, "%"), show("tensor cores active", g.TensorActive, "%"), show("memory used", g.MemoryUsedPct, "%"), users(g)}
	switch {
	case serving:
		a.add("light_load", Info, "medium", g.Name(), "The model server has spare capacity: requests are being served and none are queuing.",
			"Nothing is wrong. To save GPUs, share this one, or use fewer replicas if traffic stays this low.", evidence...)
	case *busy <= busyIdle && held:
		a.add("idle_allocation", Warning, "medium", g.Name(), "The GPU is reserved but does almost no work.",
			"Stop or scale down the workload, or share the GPU with MIG or time-slicing. First check its history: it may just be starting or between jobs.", evidence...)
	case *busy > busyIdle:
		for i := range a.s.Containers {
			if c := &a.s.Containers[i]; slices.Contains(c.GPUs, g.UUID) {
				evidence = append(evidence, show("container CPU", c.CPUCores, " cores"), show("container CPU used", c.CPULimitPct, "% of limit"), show("disk reads", c.DiskReadMBPerSec, " MB/s"))
			}
		}
		evidence = append(evidence, show("host to GPU", g.PCIeRxMBps, " MB/s"))
		a.add("gpu_underused", Warning, "medium", g.Name(), "The GPU is idle for more than half of the time. The available metrics do not show why.",
			"Profile the workload for time spent outside the GPU. Common causes are slow data loading (storage, or a single busy CPU thread, which an average hides), small batches, and waiting for other workers.", evidence...)
	}
}

func users(g *telemetry.GPU) string {
	var names []string
	for _, r := range g.Containers {
		names = append(names, r.String())
	}
	if len(names) == 0 {
		return ""
	}
	return "used by " + strings.Join(names, ", ")
}

const drain = "Drain the GPU, reset it or reboot the node, and run dcgmi diag -r 3. Contact the vendor if the error returns."

// xids holds the driver errors that point at the GPU or its link, with the
// actions of NVIDIA's XID catalog. Others, such as 13, 31 and 43, usually
// come from the application.
var xids = map[int]struct {
	what     string
	severity Severity
	action   string
}{
	48:  {"double-bit ECC error", Critical, drain},
	62:  {"internal micro-controller halt", Critical, drain},
	63:  {"a faulty memory row is being remapped", Warning, "Reset the GPU at the next opportunity so that the remap takes effect. The GPU does not need to be exchanged for this."},
	64:  {"memory row remapping failure", Critical, drain},
	74:  {"NVLink error", Warning, "Check nvidia-smi nvlink and the GPU at the other end, which may be the cause. Contact the vendor if it returns."},
	79:  {"GPU has fallen off the bus", Critical, "Drain and reboot the node, and check the GPU's seating, power and PCIe slot. Contact the vendor if it returns."},
	92:  {"high single-bit ECC error rate", Warning, "These errors were corrected. Contact the vendor if it returns."},
	94:  {"contained memory error", Warning, "Restart the application that hit the error; others are not affected. Reset the GPU when convenient."},
	95:  {"uncontained memory error", Critical, drain},
	119: {"GSP firmware timeout", Critical, "Drain and reset the GPU. If it returns, update the driver and report it to NVIDIA."},
	120: {"GSP firmware error", Critical, "Drain and reset the GPU. If it returns, update the driver and report it to NVIDIA."},
}

func (a *analysis) hardware(g *telemetry.GPU) {
	if g.RowRemapFailed != nil && *g.RowRemapFailed {
		a.add("gpu_memory_defect", Critical, "high", g.Name(), "The GPU could not remap a faulty memory row.", drain, "row remap failure flag is set")
	}
	if g.RowRemapPending != nil && *g.RowRemapPending {
		a.add("row_remap_pending", Warning, "high", g.Name(), "A memory row remap is waiting for a GPU reset.", "Drain the GPU and reset it so that the remap takes effect.", "row remap pending flag is set")
	}
	if has(g.ECCUncorrectable, 1) {
		a.add("ecc_uncorrectable", Critical, "high", g.Name(), "Uncorrectable memory errors occurred since the driver was loaded.", drain, show("uncorrectable ECC errors", g.ECCUncorrectable, ""))
	}
	if g.RecoveryAction != "" {
		a.add("recovery_required", Critical, "high", g.Name(), "The driver asks for a recovery action.", "Drain the GPU and perform the action the driver names.", "recovery action: "+g.RecoveryAction)
	}
	if has(g.LastXID, 1) {
		a.xid(g, int(*g.LastXID))
	}
}

// xid rates the last driver error. The exporter keeps the last code forever,
// so an error that is not known to be new is never critical.
func (a *analysis) xid(g *telemetry.GPU, code int) {
	const when = " First find out when it happened, in the kernel log (dmesg -T | grep -i xid)."
	recent := g.XIDChanged != nil && *g.XIDChanged
	evidence := fmt.Sprintf("last XID %d, which appeared within the window", code)
	if !recent {
		evidence = fmt.Sprintf("last XID %d; the exporter keeps the last code, so it may be old and already resolved", code)
	}
	x, hardware := xids[code]
	if !hardware {
		a.add("xid_error", Warning, "low", g.Name(), fmt.Sprintf("The driver reported XID %d, which is often caused by the application.", code),
			"Look up the code in NVIDIA's XID catalog and compare its time in the kernel log (dmesg -T | grep -i xid) with application crashes.", evidence)
		return
	}
	if recent {
		a.add("xid_hardware", x.severity, "high", g.Name(), "The driver just reported an error: "+x.what+".", x.action, evidence)
		return
	}
	a.add("xid_hardware", Warning, "low", g.Name(), "The driver reported an error at some point: "+x.what+".", "If it is recent: "+x.action+when, evidence)
}

func (a *analysis) clocks(g *telemetry.GPU, busy *float64) {
	active := func(names ...string) bool {
		return slices.ContainsFunc(names, func(n string) bool { return slices.Contains(g.ClockReasons, n) })
	}
	reasons := ""
	if len(g.ClockReasons) > 0 {
		reasons = "clock limit reasons: " + strings.Join(g.ClockReasons, ", ")
	}
	clock := ""
	var clockPct *float64
	if g.SMClockMHz != nil && has(g.MaxSMClockMHz, 1) {
		p := *g.SMClockMHz / *g.MaxSMClockMHz * 100
		clockPct = &p
		clock = fmt.Sprintf("SM clock %.0f of %.0f MHz", *g.SMClockMHz, *g.MaxSMClockMHz)
	}
	if active("hw_thermal_slowdown", "sw_thermal_slowdown") || has(g.ThermalThrottlePct, throttledTime) {
		a.add("thermal_throttling", Warning, "high", g.Name(), "The GPU lowers its clocks because it is too hot.",
			"Check airflow, fans, inlet temperature and neighboring GPUs. Until that is fixed, a lower power limit gives steadier performance.",
			show("temperature", g.TemperatureC, " C"), show("slowdown threshold", g.SlowdownTemperatureC, " C"), show("time throttled by temperature", g.ThermalThrottlePct, "%"), reasons, clock)
	}
	if active("hw_power_brake_slowdown") {
		a.add("power_brake", Warning, "high", g.Name(), "An external signal forces the GPU to slow down to save power.",
			"Check the server's power supplies and rack power capping.", reasons, clock)
	} else if active("hw_slowdown") && !active("hw_thermal_slowdown") {
		a.add("hardware_slowdown", Warning, "medium", g.Name(), "The hardware reduced the GPU's clocks.", "Check power delivery and temperature on the node.", reasons, clock)
	}
	if has(busy, busyLow) && (active("sw_power_cap") || has(g.PowerThrottlePct, throttledTime)) {
		sev, text := Info, "The GPU runs at its power limit. That is normal under full load."
		if below(clockPct, clockReduced) {
			sev, text = Warning, "The power limit costs a significant part of the GPU's clock speed."
		}
		a.add("power_limited", sev, "high", g.Name(), text, "If the limit was lowered on purpose, accept it. Otherwise compare it with the default in nvidia-smi -q -d POWER.",
			show("power", g.PowerW, " W"), show("limit", g.PowerLimitW, " W"), show("time throttled by power", g.PowerThrottlePct, "%"), reasons, clock)
	}
}

// pcieLane is the usable MB/s of one lane, by generation.
var pcieLane = map[int]float64{1: 250, 2: 500, 3: 985, 4: 1969, 5: 3938, 6: 7563}

func (a *analysis) pcie(g *telemetry.GPU, busy *float64) {
	link := ""
	if g.PCIeGen != nil && g.PCIeWidth != nil {
		link = fmt.Sprintf("link is gen %.0f x%.0f", *g.PCIeGen, *g.PCIeWidth)
		if g.PCIeMaxGen != nil && g.PCIeMaxWidth != nil {
			link += fmt.Sprintf(" of gen %.0f x%.0f", *g.PCIeMaxGen, *g.PCIeMaxWidth)
		}
	}
	// An idle GPU lowers the link generation to save power, but not its width.
	narrow := g.PCIeWidth != nil && g.PCIeMaxWidth != nil && *g.PCIeWidth < *g.PCIeMaxWidth
	slow := has(busy, busyLow) && g.PCIeGen != nil && g.PCIeMaxGen != nil && *g.PCIeGen < *g.PCIeMaxGen
	if narrow || slow {
		a.explained[g.UUID] = has(busy, busyIdle) // it cannot explain no load at all
		a.add("pcie_degraded", Warning, "medium", g.Name(), "The PCIe link runs below what the GPU and slot support.",
			"Reseat the GPU or riser and check BIOS settings. This mostly hurts data loading, offloading and multi-GPU traffic without NVLink.", link, show("utilization", busy, "%"))
	}
	if g.PCIeGen == nil || g.PCIeWidth == nil {
		return
	}
	capacity := pcieLane[int(*g.PCIeGen)] * *g.PCIeWidth
	if capacity > 0 && (has(g.PCIeRxMBps, capacity*pcieSaturated/100) || has(g.PCIeTxMBps, capacity*pcieSaturated/100)) {
		a.explained[g.UUID] = true
		a.add("pcie_saturated", Warning, "high", g.Name(), "Transfers between host and GPU use most of the PCIe bandwidth.",
			"Keep data on the GPU, avoid CPU offloading of weights or KV cache, and use NVLink for traffic between GPUs.",
			show("host to GPU", g.PCIeRxMBps, " MB/s"), show("GPU to host", g.PCIeTxMBps, " MB/s"), link, fmt.Sprintf("about %.0f MB/s usable per direction", capacity))
	}
}

func (a *analysis) container(c *telemetry.Container) {
	name := "container " + c.String()
	if has(c.OOMKills, 0.5) {
		a.add("host_oom_kill", Critical, "high", name, "The kernel killed a process in this container for exceeding its memory limit.",
			"Raise the container's memory limit or reduce host memory use, for example with fewer data loader workers.", show("OOM kills in the window", c.OOMKills, ""), show("memory used", c.MemoryLimitPct, "% of limit"))
	} else if has(c.MemoryLimitPct, hostMemoryFull) {
		a.add("host_memory_pressure", Warning, "medium", name, "The container is close to its host memory limit.",
			"Raise the memory limit or reduce host memory use before the process is killed.", show("memory used", c.MemoryLimitPct, "% of limit"))
	}

	if !has(c.CPULimitPct, cpuSaturated) && !has(c.CPUThrottledPct, cpuThrottled) {
		return
	}
	cpu := []string{show("CPU used", c.CPULimitPct, "% of limit"), show("CPU limit", c.CPULimitCores, " cores"), show("CPU throttled in", c.CPUThrottledPct, "% of periods")}
	starved := false
	for i := range a.s.GPUs {
		g := &a.s.GPUs[i]
		if slices.Contains(c.GPUs, g.UUID) && below(g.Busy(), busyLow) {
			starved = true
			a.explained[g.UUID] = true
			cpu = append(cpu, show(g.Name()+" utilization", g.Busy(), "%"))
		}
	}
	if starved {
		a.add("cpu_starvation", Warning, "high", name, "The GPU waits for the CPU: the container is out of CPU while its GPU is underused.",
			"Raise or remove the container's CPU limit. Then move preprocessing or tokenization to more workers, or to the GPU.", cpu...)
	} else {
		a.add("cpu_saturated", Info, "medium", name, "The container uses all of its CPU, though its GPU is not visibly starved.",
			"Consider a higher CPU limit, since latency may suffer.", cpu...)
	}
}

func (a *analysis) server(s *telemetry.ModelServer) {
	waiting := has(s.Waiting, waitingRequests)
	load := []string{show("requests waiting", s.Waiting, " on average"), show("running", s.Running, ""), show("KV cache used", s.KVCachePct, "%"),
		show("preemptions", s.PreemptionsPerMin, "/min"), show("time to first token p95", s.TTFTP95Ms, " ms"), show("queue time p95", s.QueueP95Ms, " ms")}
	var busiest *float64
	working := false // tensor cores or memory are heavily used
	for i := range a.s.GPUs {
		if g := &a.s.GPUs[i]; slices.Contains(s.GPUs, g.UUID) {
			if b := g.Busy(); b != nil && (busiest == nil || *b > *busiest) {
				busiest = b
			}
			working = working || has(g.TensorActive, tensorHigh) || has(g.DRAMActive, dramHigh)
			load = append(load, show(g.Name()+" utilization", g.Busy(), "%"), show("tensor cores active", g.TensorActive, "%"), show("memory interface active", g.DRAMActive, "%"))
		}
	}
	preempting := has(s.PreemptionsPerMin, 0.1)
	if has(s.KVCachePct, kvCacheFull) && (waiting || preempting) || preempting && waiting {
		// Evictions prove the shortage; a full cache with a queue suggests it.
		confidence := "medium"
		if preempting {
			confidence = "high"
		}
		a.add("kv_cache_exhausted", Warning, confidence, s.Name(), "The KV cache is full, so requests wait or are evicted and recomputed.",
			"Add replicas, or free cache space: shorter maximum context, a quantized model, a higher GPU memory fraction, or tensor parallelism over more GPUs.", load...)
		for _, id := range s.GPUs {
			a.explained[id] = true
		}
		return
	}
	if !waiting {
		return
	}
	for _, id := range s.GPUs {
		a.explained[id] = true
	}
	switch {
	case busiest == nil:
		a.add("requests_queued", Warning, "low", s.Name(), "Requests are queuing, but this endpoint could not be linked to GPU data, so the cause is unclear.",
			"Check the utilization of the GPU that serves it.", load...)
	case *busiest >= busyHigh && working:
		a.add("compute_saturated", Warning, "medium", s.Name(), "The GPU works hard and requests are queuing: demand probably exceeds its capacity.",
			"First rule out a concurrency limit: if the number of running requests sits at vLLM --max-num-seqs or SGLang --max-running-requests, try raising it. Otherwise add replicas or a faster GPU, or reduce work per request with quantization or prefix caching.", load...)
	case *busiest >= busyHigh:
		a.add("requests_queued", Warning, "low", s.Name(), "Requests are queuing and the GPU reports high utilization, but that alone does not show that it is full.",
			"Compare the number of running requests with the engine's limit (vLLM --max-num-seqs, SGLang --max-running-requests). If it sits at the limit, raise it. If not, the GPU is probably full: add replicas.", load...)
	default:
		a.add("queue_without_gpu_load", Warning, "medium", s.Name(), "Requests are queuing although the GPU and the KV cache have room.",
			"Check the engine's concurrency limits (vLLM --max-num-seqs and --max-num-batched-tokens, SGLang --max-running-requests), then CPU limits and tokenization.", load...)
	}
}

// balance looks for stragglers among the GPUs of one pod.
func (a *analysis) balance() {
	groups := map[telemetry.ContainerRef][]*telemetry.GPU{}
	var order []telemetry.ContainerRef
	for i := range a.s.GPUs {
		g := &a.s.GPUs[i]
		for _, r := range g.Containers {
			if groups[r] == nil {
				order = append(order, r)
			}
			groups[r] = append(groups[r], g)
		}
	}
	for _, r := range order {
		gpus := slices.DeleteFunc(groups[r], func(g *telemetry.GPU) bool { return g.Busy() == nil })
		if len(gpus) < minimumImbalance {
			continue
		}
		byLoad := func(x, y *telemetry.GPU) int { return cmp.Compare(*x.Busy(), *y.Busy()) }
		lo, hi := slices.MinFunc(gpus, byLoad), slices.MaxFunc(gpus, byLoad)
		if *hi.Busy()-*lo.Busy() >= imbalance {
			for _, g := range gpus {
				a.explained[g.UUID] = true
			}
			a.add("gpu_imbalance", Warning, "medium", "container "+r.String(), "Its GPUs are unevenly loaded.",
				"Check that the workload is configured to use every GPU, and how data or layers are split between them.",
				show(hi.Name()+" utilization", hi.Busy(), "%"), show(lo.Name()+" utilization", lo.Busy(), "%"))
		}
	}
}

// missing lists the conditions that no GPU had data for.
func (a *analysis) missing() []string {
	if len(a.s.GPUs) == 0 {
		return nil
	}
	var out []string
	check := func(what string, known func(*telemetry.GPU) bool) {
		n := 0
		for i := range a.s.GPUs {
			if !known(&a.s.GPUs[i]) {
				n++
			}
		}
		if n == len(a.s.GPUs) {
			out = append(out, what)
		} else if n > 0 {
			out = append(out, fmt.Sprintf("%s (missing for %d of %d GPUs)", what, n, len(a.s.GPUs)))
		}
	}
	check("idle and saturated GPUs: no utilization", func(g *telemetry.GPU) bool { return g.MIGEnabled || g.Busy() != nil })
	check("compute efficiency and memory bandwidth: no DCGM profiling metrics", func(g *telemetry.GPU) bool { return g.TensorActive != nil && g.DRAMActive != nil })
	// nvidia-smi always reports clock limits; an empty list means none apply.
	local := func(g *telemetry.GPU) bool { return slices.Contains(g.Sources, "nvidia-smi") }
	check("thermal and power throttling: no clock limit reasons or throttle times", func(g *telemetry.GPU) bool {
		return local(g) || g.ClockReasons != nil || g.ThermalThrottlePct != nil && g.PowerThrottlePct != nil
	})
	check("driver errors (XID): only the DCGM exporter reports them", func(g *telemetry.GPU) bool { return g.LastXID != nil })
	check("PCIe saturation: no link speed or transfer rate", func(g *telemetry.GPU) bool { return g.PCIeGen != nil && g.PCIeWidth != nil && g.PCIeRxMBps != nil })
	check("CPU and host memory limits: no container metrics for the GPU's workload", func(g *telemetry.GPU) bool {
		return slices.ContainsFunc(a.s.Containers, func(c telemetry.Container) bool { return slices.Contains(c.GPUs, g.UUID) })
	})
	if len(a.s.Servers) == 0 {
		out = append(out, "request queues and KV cache: no model serving metrics")
	}
	return out
}
