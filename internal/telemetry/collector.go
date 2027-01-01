package telemetry

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"net"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/prometheus/common/model"
)

// Collector combines the sources. Either may be nil.
type Collector struct {
	SMI  *SMI
	Prom *Prom
}

// ErrNoSource is returned when nothing is configured that could answer.
var ErrNoSource = errors.New("no telemetry source is available: nvidia-smi was not found on this host and Prometheus is not configured (--prometheus-url)")

var errNeedsProm = errors.New("this needs Prometheus; start the server with --prometheus-url")

// Snapshot is everything known about the matching GPUs and their workloads.
type Snapshot struct {
	GPUs       []GPU         `json:"gpus"`
	Processes  []Process     `json:"processes,omitempty"`
	Containers []Container   `json:"containers,omitempty"`
	Servers    []ModelServer `json:"model_servers,omitempty"`
	Gaps       []string      `json:"gaps,omitempty"`
}

// Snapshot reads all sources for a diagnosis. Anything unavailable is listed
// in Gaps; it fails only if no GPU data could be read at all.
func (c *Collector) Snapshot(ctx context.Context, f Filter) (*Snapshot, error) {
	samples := 1
	if c.Prom == nil {
		samples = 3 // without history, smooth over a few seconds instead
	}
	servers := c.readServers(ctx, f)
	gpus, procs, gaps, err := c.gpus(ctx, f, samples)
	if err != nil {
		return nil, err
	}
	s := &Snapshot{GPUs: gpus, Processes: procs, Gaps: gaps}
	if c.Prom == nil {
		s.Gaps = append(s.Gaps, "Container and model serving metrics unavailable: --prometheus-url is not set.")
		return s, nil
	}
	if s.Containers, err = c.containersOf(ctx, f, gpus); err != nil {
		s.Gaps = append(s.Gaps, "Container metrics unavailable: "+err.Error())
	}
	if s.Servers, err = linkServers(servers, f, gpus); err != nil {
		s.Gaps = append(s.Gaps, "Model serving metrics unavailable: "+err.Error())
	}
	return s, nil
}

// GPUs lists the matching GPUs and the containers that use them.
func (c *Collector) GPUs(ctx context.Context, f Filter) ([]GPU, []string, error) {
	gpus, _, gaps, err := c.gpus(ctx, f, 1)
	return gpus, gaps, err
}

// Processes lists the processes that use the local host's GPUs.
func (c *Collector) Processes(ctx context.Context, f Filter) ([]Process, []string, error) {
	if c.SMI == nil {
		return nil, nil, errors.New("process information needs nvidia-smi on the host this server runs on; DCGM and Prometheus do not report processes")
	}
	local, procs, err := c.SMI.Read(ctx)
	if err != nil {
		return nil, nil, err
	}
	var gaps []string
	c.nameContainers(ctx, procs, &gaps)
	procs = slices.DeleteFunc(procs, func(p Process) bool {
		return !slices.ContainsFunc(local, func(g GPU) bool { return g.UUID == p.GPUUUID && f.matchGPU(&g) })
	})
	return procs, gaps, nil
}

// Containers reports container resource use. Unless all is set, only
// containers known to use a GPU are included.
func (c *Collector) Containers(ctx context.Context, f Filter, all bool) ([]Container, []string, error) {
	if c.Prom == nil {
		return nil, nil, errNeedsProm
	}
	gpus, gaps, err := c.GPUs(ctx, f.withoutPod())
	if err != nil {
		gaps = append(gaps, "GPU data unavailable, so containers cannot be linked to GPUs: "+err.Error())
	}
	if all {
		if f.scopedToGPU() {
			return nil, nil, errors.New("include_non_gpu cannot be combined with gpu or node")
		}
		out, err := c.containers(ctx, f, nil, gpus)
		return out, gaps, err
	}
	if !slices.ContainsFunc(gpus, func(g GPU) bool { return len(g.Containers) > 0 }) {
		gaps = append(gaps, "No GPU is linked to a container. The DCGM exporter must run with Kubernetes or container labels enabled, or this server must run on the GPU host. Use include_non_gpu to list containers anyway.")
	}
	out, err := c.containersOf(ctx, f, gpus)
	return out, gaps, err
}

// Servers reports model serving metrics.
func (c *Collector) Servers(ctx context.Context, f Filter) ([]ModelServer, []string, error) {
	if c.Prom == nil {
		return nil, nil, errNeedsProm
	}
	servers := c.readServers(ctx, f)
	gpus, gaps, err := c.GPUs(ctx, f.withoutPod())
	if err != nil {
		if f.scopedToGPU() {
			return nil, gaps, err
		}
		gaps = append(gaps, "GPU data unavailable, so endpoints cannot be linked to GPUs: "+err.Error())
	}
	out, err := linkServers(servers, f, gpus)
	return out, gaps, err
}

func (f Filter) withoutPod() Filter {
	f.Namespace, f.Pod = "", ""
	return f
}

func (c *Collector) gpus(ctx context.Context, f Filter, samples int) ([]GPU, []Process, []string, error) {
	if c.SMI == nil && c.Prom == nil {
		return nil, nil, nil, ErrNoSource
	}
	var gaps []string
	var failures []error
	byKey := map[string]*GPU{}
	var procs []Process
	// Prometheus answers while nvidia-smi runs.
	dcgm := func() ([]tagged, error) { return nil, nil }
	if c.Prom != nil {
		dcgm = inBackground(func() ([]tagged, error) { return c.Prom.queryAll(ctx, gpuSignals, "", f.Window) })
	}
	if c.SMI != nil {
		local, p, err := c.sampleSMI(ctx, samples)
		if err != nil {
			failures = append(failures, err)
		}
		procs = p
		for i := range local {
			byKey[gpuKey(local[i].UUID, local[i].MIGInstance)] = &local[i]
		}
		c.nameContainers(ctx, procs, &gaps)
		for _, p := range procs {
			if g := byKey[gpuKey(p.GPUUUID, p.MIGInstance)]; g != nil && p.Container != nil {
				addRef(g, *p.Container)
			}
		}
	}
	if samples, err := dcgm(); err != nil {
		failures = append(failures, err)
	} else if c.Prom != nil {
		overlayDCGM(samples, byKey)
	}
	if len(byKey) == 0 && len(failures) > 0 {
		return nil, nil, nil, errors.Join(failures...)
	}
	for _, err := range failures {
		gaps = append(gaps, "Partial GPU data: "+err.Error())
	}

	gpus := make([]GPU, 0, len(byKey))
	for _, g := range byKey {
		if f.matchGPU(g) {
			gpus = append(gpus, *g)
		}
	}
	slices.SortFunc(gpus, func(a, b GPU) int {
		return cmp.Or(cmp.Compare(a.Node, b.Node), lessIndex(a.Index, b.Index), cmp.Compare(a.UUID, b.UUID), cmp.Compare(a.MIGInstance, b.MIGInstance))
	})
	procs = slices.DeleteFunc(procs, func(p Process) bool {
		if !slices.ContainsFunc(gpus, func(g GPU) bool { return g.UUID == p.GPUUUID }) {
			return true
		}
		return (f.Namespace != "" || f.Pod != "") && (p.Container == nil || !f.matchRef(*p.Container))
	})
	return gpus, procs, gaps, nil
}

// inBackground starts f and returns a function that waits for its result.
func inBackground[T any](f func() (T, error)) func() (T, error) {
	var v T
	var err error
	done := make(chan struct{})
	go func() {
		defer close(done)
		v, err = f()
	}()
	return func() (T, error) {
		<-done
		return v, err
	}
}

func gpuKey(uuid, mig string) string { return uuid + "/" + mig }

func addRef(g *GPU, r ContainerRef) {
	if !slices.Contains(g.Containers, r) {
		g.Containers = append(g.Containers, r)
	}
}

// sampleSMI reads nvidia-smi n times, a second apart. Rates are averaged and
// a clock limit is kept if it was active in at least half of the samples.
func (c *Collector) sampleSMI(ctx context.Context, n int) ([]GPU, []Process, error) {
	gpus, procs, err := c.SMI.Read(ctx)
	if err != nil || n <= 1 {
		return gpus, procs, err
	}
	runs := [][]GPU{gpus}
	for len(runs) < n {
		select {
		case <-ctx.Done():
			return nil, nil, ctx.Err()
		case <-time.After(time.Second):
		}
		next, _, err := c.SMI.Read(ctx)
		if err != nil {
			return nil, nil, err
		}
		runs = append(runs, next)
	}
	for i := range gpus {
		g := &gpus[i]
		for _, field := range []func(*GPU) **float64{
			func(g *GPU) **float64 { return &g.UtilPct },
			func(g *GPU) **float64 { return &g.PowerW },
			func(g *GPU) **float64 { return &g.SMClockMHz },
			func(g *GPU) **float64 { return &g.PCIeRxMBps },
			func(g *GPU) **float64 { return &g.PCIeTxMBps },
		} {
			var total, count float64
			for _, run := range runs {
				if i < len(run) && *field(&run[i]) != nil {
					total += **field(&run[i])
					count++
				}
			}
			if count > 0 {
				*field(g) = round(total / count)
			}
		}
		active := map[string]int{}
		for _, run := range runs {
			if i < len(run) {
				for _, r := range run[i].ClockReasons {
					active[r]++
				}
			}
		}
		maps.DeleteFunc(active, func(_ string, k int) bool { return 2*k < n })
		g.ClockReasons = slices.Sorted(maps.Keys(active))
	}
	return gpus, procs, nil
}

// nameContainers turns container IDs into names with cAdvisor's help.
func (c *Collector) nameContainers(ctx context.Context, procs []Process, gaps *[]string) {
	var ids []string
	for _, p := range procs {
		if p.ContainerID != "" && !slices.Contains(ids, p.ContainerID) {
			ids = append(ids, p.ContainerID)
		}
	}
	if len(ids) == 0 {
		return
	}
	if c.Prom == nil {
		*gaps = append(*gaps, "Some GPU processes run in containers, but naming them needs cAdvisor metrics in Prometheus.")
		return
	}
	v, err := c.Prom.Query(ctx, fmt.Sprintf(`container_memory_working_set_bytes{id=~".*(%s).*"}`, strings.Join(ids, "|")))
	if err != nil {
		*gaps = append(*gaps, "Container names unavailable: "+err.Error())
		return
	}
	for _, s := range v {
		ref := containerRef(s.Metric)
		if ref.Container == "" {
			continue
		}
		for i := range procs {
			if id := procs[i].ContainerID; id != "" && strings.Contains(string(s.Metric["id"]), id) {
				procs[i].Container = &ref
			}
		}
	}
}

// overlayDCGM adds Prometheus data to the GPUs in byKey, and any GPU on
// other hosts.
func overlayDCGM(samples []tagged, byKey map[string]*GPU) {
	free, reserved := map[string]float64{}, map[string]float64{}
	seen := map[string]bool{} // key and signal already set, by GPU
	for _, s := range samples {
		signal, m := s.key, s.Metric
		uuid := label(m, "UUID", "uuid")
		node := label(m, "Hostname", "node", "instance")
		if uuid == "" {
			uuid = node + "/" + string(m["gpu"])
		}
		key := gpuKey(uuid, string(m["GPU_I_ID"]))
		g := byKey[key]
		if g == nil {
			g = &GPU{UUID: uuid, MIGInstance: string(m["GPU_I_ID"])}
			byKey[key] = g
		}
		g.addSource(sourceProm)
		// Prefer the exporter's name for the node: filters on Prometheus need
		// it, and in a container the local host name is not the node's.
		g.Node = cmp.Or(label(m, "Hostname", "node"), g.Node, node)
		g.Index = cmp.Or(g.Index, string(m["gpu"]))
		g.Model = cmp.Or(g.Model, string(m["modelName"]))
		g.MIGProfile = cmp.Or(g.MIGProfile, string(m["GPU_I_PROFILE"]))
		if ref := gpuWorkload(m); ref != (ContainerRef{}) {
			addRef(g, ref)
		}

		// A shared GPU has one series per pod; keep the highest.
		set := func(p **float64) {
			v := round(float64(s.Value))
			if k := key + signal; !seen[k] || *p == nil || **p < *v {
				*p, seen[k] = v, true
			}
		}
		switch signal {
		case "util":
			set(&g.UtilPct)
		case "engine_active":
			set(&g.EngineActive)
		case "tensor_active":
			set(&g.TensorActive)
		case "dram_active":
			set(&g.DRAMActive)
		case "memory_used":
			set(&g.MemoryUsedMiB)
		case "memory_free":
			free[key] = max(free[key], float64(s.Value))
		case "memory_reserved":
			reserved[key] = max(reserved[key], float64(s.Value))
		case "temperature":
			set(&g.TemperatureC)
		case "power":
			set(&g.PowerW)
		case "power_limit":
			set(&g.PowerLimitW)
		case "sm_clock":
			set(&g.SMClockMHz)
		case "max_sm_clock":
			set(&g.MaxSMClockMHz)
		case "clock_reasons":
			if !slices.Contains(g.Sources, sourceSMI) {
				g.ClockReasons = clockReasons(uint64(s.Value))
			}
		case "thermal_throttle":
			set(&g.ThermalThrottlePct)
		case "power_throttle":
			set(&g.PowerThrottlePct)
		case "pcie_rx":
			set(&g.PCIeRxMBps)
		case "pcie_tx":
			set(&g.PCIeTxMBps)
		case "xid":
			set(&g.LastXID)
		case "xid_changed":
			g.XIDChanged = ptr(s.Value > 0 || g.XIDChanged != nil && *g.XIDChanged)
		case "pcie_gen":
			set(&g.PCIeGen)
		case "pcie_width":
			set(&g.PCIeWidth)
		case "pcie_max_gen":
			set(&g.PCIeMaxGen)
		case "pcie_max_width":
			set(&g.PCIeMaxWidth)
		case "ecc":
			set(&g.ECCUncorrectable)
		case "row_remap_failed":
			g.RowRemapFailed = ptr(s.Value > 0 || g.RowRemapFailed != nil && *g.RowRemapFailed)
		}
	}
	for key, g := range byKey {
		if fr, ok := free[key]; ok && g.MemoryTotalMiB == nil && g.MemoryUsedMiB != nil {
			g.MemoryTotalMiB = round(*g.MemoryUsedMiB + fr + reserved[key])
		}
		g.MemoryUsedPct = pct(g.MemoryUsedMiB, g.MemoryTotalMiB)
	}
}

// clockReasons decodes NVML's clock event reason bitmask with the names
// nvidia-smi uses. The result is never nil: an empty mask is an answer too.
func clockReasons(mask uint64) []string {
	out := []string{}
	for i, name := range []string{"gpu_idle", "applications_clocks_setting", "sw_power_cap", "hw_slowdown", "sync_boost",
		"sw_thermal_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown", "display_clocks_setting"} {
		if mask&(1<<i) != 0 {
			out = append(out, name)
		}
	}
	return out
}

func label(m model.Metric, names ...model.LabelName) string {
	for _, n := range names {
		if v := m[n]; v != "" {
			return string(v)
		}
	}
	return ""
}

// containerRef reads the workload labels; plain Docker has only a name.
func containerRef(m model.Metric) ContainerRef {
	r := ContainerRef{string(m["namespace"]), string(m["pod"]), string(m["container"])}
	if r.Pod == "" {
		r = ContainerRef{Container: label(m, "container", "container_name", "name")}
	}
	return r
}

// gpuWorkload reads which container a DCGM series belongs to. Without
// honor_labels, Prometheus moves the workload's labels to exported_*, and pod
// and namespace describe the exporter itself.
func gpuWorkload(m model.Metric) ContainerRef {
	if _, moved := m["exported_pod"]; moved {
		return ContainerRef{string(m["exported_namespace"]), string(m["exported_pod"]), string(m["exported_container"])}
	}
	if r := containerRef(m); !strings.Contains(r.Pod+r.Container, "dcgm-exporter") {
		return r
	}
	return ContainerRef{}
}

// containersOf reports the containers that use the given GPUs.
func (c *Collector) containersOf(ctx context.Context, f Filter, gpus []GPU) ([]Container, error) {
	var refs []ContainerRef
	for _, g := range gpus {
		for _, r := range g.Containers {
			if f.matchRef(r) && !slices.Contains(refs, r) {
				refs = append(refs, r)
			}
		}
	}
	if len(refs) == 0 {
		return nil, nil
	}
	return c.containers(ctx, f, refs, gpus)
}

// containers queries cAdvisor for refs, or for everything in f if refs is nil.
func (c *Collector) containers(ctx context.Context, f Filter, refs []ContainerRef, gpus []GPU) ([]Container, error) {
	const real = `image!="",container!="POD"`
	var selectors []string
	if refs == nil {
		selectors = []string{matcher("namespace", f.Namespace) + matcher("pod", f.Pod) + real}
	} else {
		var namespaces, pods, names []string
		for _, r := range refs {
			if r.Pod != "" {
				namespaces, pods = append(namespaces, regexp.QuoteMeta(r.Namespace)), append(pods, regexp.QuoteMeta(r.Pod))
			} else {
				names = append(names, regexp.QuoteMeta(r.Container))
			}
		}
		if pods != nil {
			selectors = append(selectors, real+fmt.Sprintf(",namespace=~%q,pod=~%q", anyOf(namespaces), anyOf(pods)))
		}
		if names != nil {
			selectors = append(selectors, real+fmt.Sprintf(`,pod="",name=~%q`, anyOf(names)))
		}
	}
	found := map[string]*Container{}
	for _, sel := range selectors {
		samples, err := c.Prom.queryAll(ctx, containerSignals, sel, f.Window)
		if err != nil {
			return nil, err
		}
		for _, s := range samples {
			ref := containerRef(s.Metric)
			// In Kubernetes a series without a container name is the pod's sandbox.
			if s.Metric["pod"] != "" && s.Metric["container"] == "" || ref.Container == "" {
				continue
			}
			if refs != nil && !slices.ContainsFunc(refs, ref.Matches) {
				continue
			}
			node := label(s.Metric, "node", "instance")
			key := ref.String() + "@" + node
			k := found[key]
			if k == nil {
				k = &Container{ContainerRef: ref, Node: node, GPUs: gpusOf(gpus, ref)}
				found[key] = k
			}
			v := round(float64(s.Value))
			// Zero, or a number beyond any real host, means "no limit".
			limit := v
			if *v <= 0 || *v > 1<<40 {
				limit = nil
			}
			switch s.key {
			case "cpu":
				k.CPUCores = v
			case "cpu_limit":
				k.CPULimitCores = limit
			case "cpu_throttled":
				k.CPUThrottledPct = v
			case "memory":
				k.MemoryMiB = v
			case "memory_limit":
				k.MemoryLimitMiB = limit
			case "oom":
				k.OOMKills = v
			case "disk_read":
				k.DiskReadMBPerSec = v
			}
		}
	}
	out := make([]Container, 0, len(found))
	for _, k := range found {
		k.CPULimitPct = pct(k.CPUCores, k.CPULimitCores)
		k.MemoryLimitPct = pct(k.MemoryMiB, k.MemoryLimitMiB)
		out = append(out, *k)
	}
	slices.SortFunc(out, func(a, b Container) int {
		return cmp.Or(cmp.Compare(len(b.GPUs), len(a.GPUs)), cmp.Compare(a.String(), b.String()), cmp.Compare(a.Node, b.Node))
	})
	return out, nil
}

// readServers starts reading the serving endpoints in f's namespace and pod.
// The result waits for them.
func (c *Collector) readServers(ctx context.Context, f Filter) func() ([]ModelServer, error) {
	if c.Prom == nil {
		return func() ([]ModelServer, error) { return nil, nil }
	}
	return inBackground(func() ([]ModelServer, error) {
		results := make(map[string]func() ([]tagged, error))
		for engine, signals := range serverSignals {
			results[engine] = inBackground(func() ([]tagged, error) {
				return c.Prom.queryAll(ctx, signals, matcher("namespace", f.Namespace)+matcher("pod", f.Pod), f.Window)
			})
		}
		found := map[string]*ModelServer{}
		for engine, wait := range results {
			samples, err := wait()
			if err != nil {
				return nil, err
			}
			for _, s := range samples {
				m := s.Metric
				key := engine + m.String()
				x := found[key]
				if x == nil {
					x = &ModelServer{Engine: engine, Model: string(m["model_name"]), Instance: string(m["instance"]), Job: string(m["job"]),
						ContainerRef: ContainerRef{string(m["namespace"]), string(m["pod"]), string(m["container"])}}
					found[key] = x
				}
				dst := map[string]**float64{
					"running": &x.Running, "waiting": &x.Waiting, "waiting_max": &x.WaitingMax, "kv_cache": &x.KVCachePct,
					"preemptions": &x.PreemptionsPerMin, "requests": &x.RequestsPerSec, "prompt_tokens": &x.PromptTokensPerS,
					"output_tokens": &x.OutputTokensPerS, "ttft_p50": &x.TTFTP50Ms, "ttft_p95": &x.TTFTP95Ms,
					"itl_p95": &x.ITLP95Ms, "queue_p95": &x.QueueP95Ms, "e2e_p95": &x.E2EP95Ms,
				}[s.key]
				*dst = round(float64(s.Value))
			}
		}
		var out []ModelServer
		for _, x := range found {
			out = append(out, *x)
		}
		return out, nil
	})
}

// linkServers waits for the endpoints and finds the GPUs behind them. When f
// names a GPU or node, only endpoints linked to the given GPUs are included.
func linkServers(servers func() ([]ModelServer, error), f Filter, gpus []GPU) ([]ModelServer, error) {
	found, err := servers()
	if err != nil {
		return nil, err
	}
	out := make([]ModelServer, 0, len(found))
	for _, x := range found {
		ref := x.ContainerRef
		if ref.Pod == "" && ref.Container == "" {
			// With Compose, the scrape address is usually the container name.
			if host, _, err := net.SplitHostPort(x.Instance); err == nil {
				ref.Namespace, ref.Container = "", host
			}
		}
		x.GPUs = gpusOf(gpus, ref)
		if f.scopedToGPU() && len(x.GPUs) == 0 {
			continue
		}
		out = append(out, x)
	}
	slices.SortFunc(out, func(a, b ModelServer) int {
		return cmp.Or(cmp.Compare(a.Name(), b.Name()), cmp.Compare(a.Instance, b.Instance))
	})
	return out, nil
}

func gpusOf(gpus []GPU, ref ContainerRef) []string {
	var out []string
	for _, g := range gpus {
		if slices.ContainsFunc(g.Containers, ref.Matches) && !slices.Contains(out, g.UUID) {
			out = append(out, g.UUID)
		}
	}
	return out
}

func anyOf(values []string) string {
	slices.Sort(values)
	return strings.Join(slices.Compact(values), "|")
}

// matcher is an exact label matcher with a trailing comma, which PromQL
// allows before the closing brace, or "" if unset.
func matcher(name, value string) string {
	if value == "" {
		return ""
	}
	return name + "=" + strconv.Quote(value) + ","
}
