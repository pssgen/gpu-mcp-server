// Package telemetry reads GPU, container and model serving state from
// nvidia-smi on the local host and from Prometheus.
package telemetry

import (
	"math"
	"slices"
	"strconv"
	"time"
)

// Every measurement is a pointer: nil means "not reported", which is very
// different from zero. GPUs with MIG enabled, for example, report no
// utilization at all.

// GPU is one physical GPU, or one MIG instance when MIGInstance is set.
type GPU struct {
	Node        string   `json:"node,omitempty"`
	Index       string   `json:"index,omitempty"`
	UUID        string   `json:"uuid"`
	Model       string   `json:"model,omitempty"`
	MIGEnabled  bool     `json:"mig_enabled,omitempty"`
	MIGInstance string   `json:"mig_instance,omitempty" jsonschema:"GPU instance ID when this entry is a MIG slice"`
	MIGProfile  string   `json:"mig_profile,omitempty"`
	Sources     []string `json:"sources" jsonschema:"nvidia-smi values are instantaneous; prometheus values are averaged over the window, and win when both exist"`

	UtilPct        *float64 `json:"util_pct,omitempty" jsonschema:"share of time any kernel was running; 100 does not mean the GPU is fully used"`
	EngineActive   *float64 `json:"engine_active_pct,omitempty"`
	TensorActive   *float64 `json:"tensor_active_pct,omitempty" jsonschema:"share of cycles the tensor cores were busy"`
	DRAMActive     *float64 `json:"dram_active_pct,omitempty" jsonschema:"share of cycles GPU memory was moving data"`
	MemoryUsedMiB  *float64 `json:"memory_used_mib,omitempty"`
	MemoryTotalMiB *float64 `json:"memory_total_mib,omitempty"`
	MemoryUsedPct  *float64 `json:"memory_used_pct,omitempty"`

	TemperatureC         *float64 `json:"temperature_c,omitempty" jsonschema:"highest value in the window"`
	SlowdownTemperatureC *float64 `json:"slowdown_temperature_c,omitempty"`
	PowerW               *float64 `json:"power_w,omitempty"`
	PowerLimitW          *float64 `json:"power_limit_w,omitempty"`
	SMClockMHz           *float64 `json:"sm_clock_mhz,omitempty"`
	MaxSMClockMHz        *float64 `json:"max_sm_clock_mhz,omitempty"`
	ClockReasons         []string `json:"clock_limit_reasons,omitempty" jsonschema:"why clocks are currently held below maximum"`
	ThermalThrottlePct   *float64 `json:"thermal_throttle_pct,omitempty" jsonschema:"share of the window spent throttled by temperature"`
	PowerThrottlePct     *float64 `json:"power_throttle_pct,omitempty" jsonschema:"share of the window spent throttled by power"`

	PCIeRxMBps   *float64 `json:"pcie_rx_mb_per_s,omitempty" jsonschema:"host to GPU"`
	PCIeTxMBps   *float64 `json:"pcie_tx_mb_per_s,omitempty" jsonschema:"GPU to host"`
	PCIeGen      *float64 `json:"pcie_gen,omitempty"`
	PCIeMaxGen   *float64 `json:"pcie_max_gen,omitempty"`
	PCIeWidth    *float64 `json:"pcie_width,omitempty"`
	PCIeMaxWidth *float64 `json:"pcie_max_width,omitempty"`

	LastXID          *float64 `json:"last_xid,omitempty" jsonschema:"last NVIDIA driver error code since the exporter started; not necessarily recent"`
	XIDChanged       *bool    `json:"last_xid_changed_in_window,omitempty" jsonschema:"true if the code appeared within the window; false can also mean that the same error repeated"`
	ECCUncorrectable *float64 `json:"ecc_uncorrectable,omitempty" jsonschema:"since the last driver load"`
	RowRemapFailed   *bool    `json:"row_remap_failed,omitempty"`
	RowRemapPending  *bool    `json:"row_remap_pending,omitempty"`
	RecoveryAction   string   `json:"recovery_action,omitempty" jsonschema:"recovery step the driver asks for"`

	Containers []ContainerRef `json:"containers,omitempty" jsonschema:"containers known to use this GPU"`
}

// Busy is the best available measure of how occupied the GPU is, in percent.
func (g *GPU) Busy() *float64 {
	if g.UtilPct != nil {
		return g.UtilPct
	}
	return g.EngineActive
}

// Name identifies the GPU in text meant for people.
func (g *GPU) Name() string {
	s := "GPU " + g.Index
	if g.Index == "" {
		s = g.UUID
	}
	if g.MIGInstance != "" {
		s += " MIG " + g.MIGInstance
	}
	if g.Node != "" {
		s += " on " + g.Node
	}
	return s
}

func (g *GPU) addSource(s string) {
	if !slices.Contains(g.Sources, s) {
		g.Sources = append(g.Sources, s)
	}
}

// ContainerRef names a container. Containers outside Kubernetes have only
// a Container name.
type ContainerRef struct {
	Namespace string `json:"namespace,omitempty"`
	Pod       string `json:"pod,omitempty"`
	Container string `json:"container,omitempty"`
}

func (r ContainerRef) String() string {
	s := r.Container
	if r.Pod != "" {
		s = r.Namespace + "/" + r.Pod
		if r.Container != "" {
			s += "/" + r.Container
		}
	}
	return s
}

// Matches reports whether two references can be the same container. A missing
// container name matches every container of the pod.
func (r ContainerRef) Matches(o ContainerRef) bool {
	if r.Pod == "" && r.Container == "" || o.Pod == "" && o.Container == "" {
		return false
	}
	return r.Namespace == o.Namespace && r.Pod == o.Pod &&
		(r.Container == o.Container || r.Pod != "" && (r.Container == "" || o.Container == ""))
}

// Process is a process holding a GPU context on the local host.
type Process struct {
	PID         int           `json:"pid"`
	Name        string        `json:"name"`
	Type        string        `json:"type,omitempty" jsonschema:"C is compute, G is graphics"`
	GPUUUID     string        `json:"gpu_uuid"`
	GPUIndex    string        `json:"gpu_index,omitempty"`
	MIGInstance string        `json:"mig_instance,omitempty"`
	MemoryMiB   *float64      `json:"memory_mib,omitempty"`
	ContainerID string        `json:"container_id,omitempty"`
	Container   *ContainerRef `json:"container,omitempty"`
}

// Container is a container's host resource use over the window.
type Container struct {
	ContainerRef
	Node             string   `json:"node,omitempty"`
	GPUs             []string `json:"gpus,omitempty" jsonschema:"UUIDs of the GPUs this container uses"`
	CPUCores         *float64 `json:"cpu_cores,omitempty"`
	CPULimitCores    *float64 `json:"cpu_limit_cores,omitempty"`
	CPULimitPct      *float64 `json:"cpu_used_of_limit_pct,omitempty"`
	CPUThrottledPct  *float64 `json:"cpu_throttled_pct,omitempty" jsonschema:"share of CFS periods in which the container ran out of CPU quota"`
	MemoryMiB        *float64 `json:"memory_mib,omitempty"`
	MemoryLimitMiB   *float64 `json:"memory_limit_mib,omitempty"`
	MemoryLimitPct   *float64 `json:"memory_used_of_limit_pct,omitempty"`
	OOMKills         *float64 `json:"oom_kills,omitempty"`
	DiskReadMBPerSec *float64 `json:"disk_read_mb_per_s,omitempty"`
}

// ModelServer is one vLLM or SGLang endpoint over the window.
type ModelServer struct {
	Engine   string `json:"engine"`
	Model    string `json:"model,omitempty"`
	Instance string `json:"instance,omitempty"`
	Job      string `json:"job,omitempty"`
	ContainerRef
	GPUs []string `json:"gpus,omitempty" jsonschema:"UUIDs of the GPUs behind this endpoint, when they could be linked"`

	Running           *float64 `json:"requests_running,omitempty"`
	Waiting           *float64 `json:"requests_waiting,omitempty"`
	WaitingMax        *float64 `json:"requests_waiting_max,omitempty"`
	KVCachePct        *float64 `json:"kv_cache_used_pct,omitempty"`
	PreemptionsPerMin *float64 `json:"preemptions_per_min,omitempty"`
	RequestsPerSec    *float64 `json:"requests_per_s,omitempty"`
	PromptTokensPerS  *float64 `json:"prompt_tokens_per_s,omitempty"`
	OutputTokensPerS  *float64 `json:"output_tokens_per_s,omitempty"`
	TTFTP50Ms         *float64 `json:"ttft_p50_ms,omitempty" jsonschema:"time to first token"`
	TTFTP95Ms         *float64 `json:"ttft_p95_ms,omitempty"`
	ITLP95Ms          *float64 `json:"inter_token_p95_ms,omitempty"`
	QueueP95Ms        *float64 `json:"queue_time_p95_ms,omitempty"`
	E2EP95Ms          *float64 `json:"e2e_latency_p95_ms,omitempty"`
}

// Name identifies the endpoint in text meant for people.
func (s *ModelServer) Name() string {
	n := s.Engine
	if s.Model != "" {
		n += " " + s.Model
	}
	if r := s.ContainerRef.String(); r != "" {
		return n + " in " + r
	}
	return n + " at " + s.Instance
}

// Filter narrows a read. Empty fields match everything.
type Filter struct {
	Node      string
	GPU       string // UUID or index
	Namespace string
	Pod       string
	Window    time.Duration
}

func (f Filter) matchGPU(g *GPU) bool {
	if f.Node != "" && f.Node != g.Node || f.GPU != "" && f.GPU != g.UUID && f.GPU != g.Index {
		return false
	}
	return f.Namespace == "" && f.Pod == "" || slices.ContainsFunc(g.Containers, f.matchRef)
}

func (f Filter) matchRef(r ContainerRef) bool {
	return (f.Namespace == "" || f.Namespace == r.Namespace) && (f.Pod == "" || f.Pod == r.Pod)
}

func (f Filter) scopedToGPU() bool { return f.Node != "" || f.GPU != "" }

func ptr[T any](v T) *T { return &v }

// round keeps two decimals, which is all an agent needs to read.
func round(v float64) *float64 { return ptr(math.Round(v*100) / 100) }

func pct(part, whole *float64) *float64 {
	if part == nil || whole == nil || *whole <= 0 {
		return nil
	}
	return round(*part / *whole * 100)
}

// less orders GPU indexes numerically: 2 before 10.
func lessIndex(a, b string) int {
	x, errX := strconv.Atoi(a)
	y, errY := strconv.Atoi(b)
	if errX != nil || errY != nil {
		x, y = len(a), len(b)
	}
	return x - y
}
