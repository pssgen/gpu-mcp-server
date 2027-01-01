package telemetry

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"

	"github.com/prometheus/common/model"
)

const (
	maxSeries = 16
	maxPoints = 30
)

// historyMetrics maps the names agents use to a signal. Serving metrics read
// every engine.
var historyMetrics = map[string]struct {
	signal  string
	serving bool
	unit    string
}{
	"gpu_util":            {"util", false, "percent"},
	"gpu_tensor_active":   {"tensor_active", false, "percent"},
	"gpu_dram_active":     {"dram_active", false, "percent"},
	"gpu_memory_used":     {"memory_used", false, "MiB"},
	"gpu_temperature":     {"temperature", false, "celsius"},
	"gpu_power":           {"power", false, "watts"},
	"gpu_sm_clock":        {"sm_clock", false, "MHz"},
	"gpu_pcie_rx":         {"pcie_rx", false, "MB/s"},
	"requests_running":    {"running", true, "requests"},
	"requests_waiting":    {"waiting", true, "requests"},
	"kv_cache_used":       {"kv_cache", true, "percent"},
	"preemptions":         {"preemptions", true, "per minute"},
	"output_tokens":       {"output_tokens", true, "tokens/s"},
	"ttft_p95":            {"ttft_p95", true, "ms"},
	"inter_token_p95":     {"itl_p95", true, "ms"},
	"request_latency_p95": {"e2e_p95", true, "ms"},
}

// HistoryMetrics lists the metric names History accepts.
func HistoryMetrics() []string { return slices.Sorted(maps.Keys(historyMetrics)) }

// History is how a metric developed over a window.
type History struct {
	Metric string   `json:"metric"`
	Unit   string   `json:"unit"`
	Window string   `json:"window"`
	Step   string   `json:"step" jsonschema:"time between points"`
	Series []Series `json:"series"`
	Gaps   []string `json:"gaps,omitempty"`
}

// Series is one GPU or serving endpoint.
type Series struct {
	Labels map[string]string `json:"labels"`
	Min    float64           `json:"min"`
	Avg    float64           `json:"avg"`
	Max    float64           `json:"max"`
	Last   float64           `json:"last"`
	Trend  string            `json:"trend" jsonschema:"rising, falling or steady, comparing the last third of the window with the first"`
	Start  time.Time         `json:"start"`
	Points []*float64        `json:"points" jsonschema:"oldest first, one per step from start; null where there was no data"`
}

// History reads a metric over f.Window. f.GPU must be a UUID here.
func (c *Collector) History(ctx context.Context, metric string, f Filter) (*History, error) {
	if c.Prom == nil {
		return nil, errNeedsProm
	}
	h, ok := historyMetrics[metric]
	if !ok {
		return nil, fmt.Errorf("unknown metric %q; use one of %s", metric, strings.Join(HistoryMetrics(), ", "))
	}
	step := max(f.Window/maxPoints, 15*time.Second).Round(time.Second)
	inner := max(step, 2*time.Minute) // rates need several scrapes
	out := &History{Metric: metric, Unit: h.unit, Window: model.Duration(f.Window).String(), Step: model.Duration(step).String()}

	sets := map[string][]signal{"": gpuSignals}
	matchers := ""
	if h.serving {
		if f.scopedToGPU() {
			return nil, fmt.Errorf("%s belongs to a serving endpoint; filter by namespace and pod instead of gpu or node", metric)
		}
		sets = serverSignals
		matchers = matcher("namespace", f.Namespace) + matcher("pod", f.Pod)
	} else {
		if f.Namespace != "" || f.Pod != "" {
			return nil, fmt.Errorf("%s belongs to a GPU; filter by gpu or node instead of namespace or pod", metric)
		}
		matchers = matcher("UUID", f.GPU) + matcher("Hostname", f.Node)
	}
	for _, engine := range slices.Sorted(maps.Keys(sets)) {
		i := slices.IndexFunc(sets[engine], func(s signal) bool { return s.key == h.signal })
		m, err := c.Prom.queryRange(ctx, sets[engine][i].expr(matchers, inner), f.Window, step)
		if err != nil {
			return nil, err
		}
		for _, s := range m {
			if x, ok := summarize(s, step); ok {
				if engine != "" {
					x.Labels["engine"] = engine
				}
				out.Series = append(out.Series, x)
			}
		}
	}
	slices.SortFunc(out.Series, func(a, b Series) int { return cmp.Compare(b.Avg, a.Avg) })
	if n := len(out.Series); n > maxSeries {
		out.Series = out.Series[:maxSeries]
		out.Gaps = append(out.Gaps, fmt.Sprintf("Showing the %d series with the highest average of %d; narrow the filter to see others.", maxSeries, n))
	}
	if len(out.Series) == 0 {
		out.Gaps = append(out.Gaps, "No data for this metric and filter. Use check_telemetry to see which metrics exist.")
	}
	return out, nil
}

func summarize(s *model.SampleStream, step time.Duration) (Series, bool) {
	x := Series{Labels: map[string]string{}}
	for _, l := range []model.LabelName{"Hostname", "gpu", "UUID", "GPU_I_ID", "instance", "model_name"} {
		if v := s.Metric[l]; v != "" {
			x.Labels[string(l)] = string(v)
		}
	}
	if r := gpuWorkload(s.Metric); r != (ContainerRef{}) {
		x.Labels["workload"] = r.String()
	}
	var values []float64
	var start, prev model.Time
	for _, p := range s.Values {
		if !finite(float64(p.Value)) {
			continue
		}
		v := *round(float64(p.Value))
		if len(values) == 0 {
			start, x.Min, x.Max = p.Timestamp, v, v
		} else {
			for t := prev.Add(step); t.Before(p.Timestamp) && len(x.Points) <= maxPoints; t = t.Add(step) {
				x.Points = append(x.Points, nil)
			}
		}
		prev = p.Timestamp
		values = append(values, v)
		x.Points = append(x.Points, &v)
		x.Min, x.Max = min(x.Min, v), max(x.Max, v)
	}
	if len(values) == 0 {
		return x, false
	}
	x.Start = start.Time().UTC()
	x.Avg, x.Last = *round(mean(values)), values[len(values)-1]
	x.Trend = "steady"
	if third := len(values) / 3; third > 0 {
		// Small moves relative to the level are noise.
		d := mean(values[len(values)-third:]) - mean(values[:third])
		if noise := max(0.1*max(x.Avg, -x.Avg), 0.01); d > noise {
			x.Trend = "rising"
		} else if d < -noise {
			x.Trend = "falling"
		}
	}
	return x, true
}

func mean(v []float64) float64 {
	var t float64
	for _, x := range v {
		t += x
	}
	return t / float64(len(v))
}

// SourceStatus says whether a source works.
type SourceStatus struct {
	Name   string `json:"name"`
	OK     bool   `json:"ok"`
	Detail string `json:"detail"`
}

// Coverage is how many series exist for one signal.
type Coverage struct {
	Group  string `json:"group"`
	Signal string `json:"signal"`
	Series int    `json:"series"`
}

// Check tests each source and counts the series behind each signal.
func (c *Collector) Check(ctx context.Context, window time.Duration) ([]SourceStatus, []Coverage) {
	var sources []SourceStatus
	if c.SMI == nil {
		sources = append(sources, SourceStatus{sourceSMI, false, "not found on this host; process information is unavailable"})
	} else if gpus, procs, err := c.SMI.Read(ctx); err != nil {
		sources = append(sources, SourceStatus{sourceSMI, false, err.Error()})
	} else {
		sources = append(sources, SourceStatus{sourceSMI, true, fmt.Sprintf("%d GPUs or MIG instances and %d processes on this host", len(gpus), len(procs))})
	}
	if c.Prom == nil {
		return append(sources, SourceStatus{sourceProm, false, "--prometheus-url is not set; container, model serving and history tools are unavailable"}), nil
	}
	groups := []struct {
		name    string
		signals []signal
	}{{"gpu", gpuSignals}, {"container", containerSignals}, {"vllm", serverSignals["vllm"]}, {"sglang", serverSignals["sglang"]}}
	var counted []signal
	for _, group := range groups {
		for _, s := range group.signals {
			counted = append(counted, signal{key: group.name + "/" + s.key, exprs: []string{"count(" + s.expr("", window) + ")"}})
		}
	}
	samples, err := c.Prom.queryAll(ctx, counted, "", window)
	if err != nil {
		return append(sources, SourceStatus{sourceProm, false, err.Error()}), nil
	}
	counts := map[string]int{}
	for _, s := range samples {
		counts[s.key] = int(s.Value)
	}
	var coverage []Coverage
	for _, group := range groups {
		for _, s := range group.signals {
			coverage = append(coverage, Coverage{group.name, s.what, counts[group.name+"/"+s.key]})
		}
	}
	return append(sources, SourceStatus{sourceProm, true, "reachable"}), coverage
}
