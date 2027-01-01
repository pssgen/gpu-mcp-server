package telemetry

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/prometheus/client_golang/api"
	promv1 "github.com/prometheus/client_golang/api/prometheus/v1"
	"github.com/prometheus/common/model"
	"golang.org/x/sync/errgroup"
)

const sourceProm = "prometheus"

// Prom runs read-only queries against a Prometheus-compatible API.
type Prom struct{ api promv1.API }

// NewProm connects to url. If tokenFile is set, its content is sent as a
// bearer token and read again for every request, so it can be rotated.
func NewProm(url, tokenFile string) (*Prom, error) {
	c, err := api.NewClient(api.Config{Address: url, RoundTripper: bearer{tokenFile, api.DefaultRoundTripper}})
	if err != nil {
		return nil, fmt.Errorf("invalid Prometheus URL: %w", err)
	}
	return &Prom{promv1.NewAPI(c)}, nil
}

type bearer struct {
	file string
	next http.RoundTripper
}

func (b bearer) RoundTrip(r *http.Request) (*http.Response, error) {
	if b.file != "" {
		token, err := os.ReadFile(b.file)
		if err != nil {
			return nil, fmt.Errorf("cannot read the Prometheus token file: %w", err)
		}
		r = r.Clone(r.Context())
		r.Header.Set("Authorization", "Bearer "+strings.TrimSpace(string(token)))
	}
	return b.next.RoundTrip(r)
}

// Query runs an instant query and drops samples that are not finite numbers,
// which is what quantiles over an idle histogram return.
func (p *Prom) Query(ctx context.Context, expr string) (model.Vector, error) {
	v, _, _, err := p.api.Query(ctx, expr, time.Now())
	if err != nil {
		return nil, fmt.Errorf("prometheus query failed: %w", err)
	}
	switch v := v.(type) {
	case model.Vector:
		out := v[:0]
		for _, s := range v {
			if finite(float64(s.Value)) {
				out = append(out, s)
			}
		}
		return out, nil
	case *model.Scalar:
		return model.Vector{{Value: v.Value, Timestamp: v.Timestamp}}, nil
	}
	return nil, fmt.Errorf("the query returned a %s; only instant vectors and scalars are supported", v.Type())
}

func (p *Prom) queryRange(ctx context.Context, expr string, window, step time.Duration) (model.Matrix, error) {
	now := time.Now()
	v, _, _, err := p.api.QueryRange(ctx, expr, promv1.Range{Start: now.Add(-window), End: now, Step: step})
	if err != nil {
		return nil, fmt.Errorf("prometheus query failed: %w", err)
	}
	m, ok := v.(model.Matrix)
	if !ok {
		return nil, fmt.Errorf("prometheus returned a %s instead of a matrix", v.Type())
	}
	return m, nil
}

// signal is one measurement, however the installed exporter spells it.
type signal struct {
	key   string
	what  string // for people
	exprs []string
}

// expr fills in the placeholders. Alternatives are joined with "or", so a
// fleet with mixed exporter versions still gives one answer per GPU.
func (s signal) expr(matchers string, window time.Duration) string {
	r := strings.NewReplacer("$sel", matchers, "$w", model.Duration(window).String())
	parts := make([]string, len(s.exprs))
	for i, e := range s.exprs {
		parts[i] = "(" + r.Replace(e) + ")"
	}
	return strings.Join(parts, " or ")
}

// tagged is a sample together with the signal it belongs to.
type tagged struct {
	key string
	*model.Sample
}

const (
	signalLabel = "gpu_mcp_signal"
	// Enough to save most round trips, yet small enough to let Prometheus
	// work in parallel and to stay clear of its limits for a single query.
	signalsPerQuery = 7
)

// queryAll evaluates every signal. Several share one request: each result
// carries its signal in an extra label, which is removed again here.
func (p *Prom) queryAll(ctx context.Context, signals []signal, matchers string, window time.Duration) ([]tagged, error) {
	groups := slices.Collect(slices.Chunk(signals, signalsPerQuery))
	results := make([]model.Vector, len(groups))
	g, ctx := errgroup.WithContext(ctx)
	for i, group := range groups {
		g.Go(func() (err error) {
			parts := make([]string, len(group))
			for j, s := range group {
				parts[j] = fmt.Sprintf(`label_replace(%s, "%s", "%s", "", "")`, s.expr(matchers, window), signalLabel, s.key)
			}
			results[i], err = p.Query(ctx, strings.Join(parts, " or "))
			return err
		})
	}
	if err := g.Wait(); err != nil {
		return nil, err
	}
	var out []tagged
	for _, v := range results {
		for _, s := range v {
			key := string(s.Metric[signalLabel])
			delete(s.Metric, signalLabel)
			out = append(out, tagged{key, s})
		}
	}
	return out, nil
}

func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

// gpuSignals reads DCGM exporter metrics. Version 4.9 renamed most of them
// and moved to base units, and 4.10 renamed the PCIe rates; both the new and
// the old names are accepted.
var gpuSignals = []signal{
	{"util", "GPU utilization", []string{"avg_over_time(DCGM_FI_DEV_GPU_UTIL_RATIO{$sel}[$w]) * 100", "avg_over_time(DCGM_FI_DEV_GPU_UTIL{$sel}[$w]) * 1"}},
	{"engine_active", "graphics engine activity", []string{"avg_over_time(DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO{$sel}[$w]) * 100", "avg_over_time(DCGM_FI_PROF_GR_ENGINE_ACTIVE{$sel}[$w]) * 100"}},
	{"tensor_active", "tensor core activity", []string{"avg_over_time(DCGM_FI_PROF_TENSOR_UTIL_RATIO{$sel}[$w]) * 100", "avg_over_time(DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{$sel}[$w]) * 100"}},
	{"dram_active", "GPU memory bandwidth activity", []string{"avg_over_time(DCGM_FI_PROF_DRAM_UTIL_RATIO{$sel}[$w]) * 100", "avg_over_time(DCGM_FI_PROF_DRAM_ACTIVE{$sel}[$w]) * 100"}},
	{"memory_used", "GPU memory used", []string{"last_over_time(DCGM_FI_DEV_FB_USED_BYTES{$sel}[$w]) / 1048576", "last_over_time(DCGM_FI_DEV_FB_USED{$sel}[$w]) * 1"}},
	{"memory_free", "GPU memory free", []string{"last_over_time(DCGM_FI_DEV_FB_FREE_BYTES{$sel}[$w]) / 1048576", "last_over_time(DCGM_FI_DEV_FB_FREE{$sel}[$w]) * 1"}},
	{"memory_reserved", "GPU memory reserved", []string{"last_over_time(DCGM_FI_DEV_FB_RESERVED_BYTES{$sel}[$w]) / 1048576", "last_over_time(DCGM_FI_DEV_FB_RESERVED{$sel}[$w]) * 1"}},
	{"temperature", "GPU temperature", []string{"max_over_time(DCGM_FI_DEV_GPU_TEMP_CELSIUS{$sel}[$w]) * 1", "max_over_time(DCGM_FI_DEV_GPU_TEMP{$sel}[$w]) * 1"}},
	{"power", "power draw", []string{"avg_over_time(DCGM_FI_DEV_BOARD_POWER_WATTS{$sel}[$w]) * 1", "avg_over_time(DCGM_FI_DEV_POWER_USAGE{$sel}[$w]) * 1"}},
	{"power_limit", "power limit", []string{"last_over_time(DCGM_FI_DEV_BOARD_POWER_LIMIT_ENFORCED_WATTS{$sel}[$w]) * 1", "last_over_time(DCGM_FI_DEV_ENFORCED_POWER_LIMIT{$sel}[$w]) * 1", "last_over_time(DCGM_FI_DEV_POWER_MGMT_LIMIT{$sel}[$w]) * 1"}},
	{"sm_clock", "SM clock", []string{"avg_over_time(DCGM_FI_DEV_SM_CLOCK_HERTZ{$sel}[$w]) / 1e6", "avg_over_time(DCGM_FI_DEV_SM_CLOCK{$sel}[$w]) * 1"}},
	{"max_sm_clock", "maximum SM clock", []string{"last_over_time(DCGM_FI_DEV_SM_MAX_CLOCK_HERTZ{$sel}[$w]) / 1e6", "last_over_time(DCGM_FI_DEV_MAX_SM_CLOCK{$sel}[$w]) * 1"}},
	{"clock_reasons", "clock limit reasons", []string{"last_over_time(DCGM_FI_DEV_CLOCKS_EVENT_REASONS{$sel}[$w]) * 1", "last_over_time(DCGM_FI_DEV_CLOCK_THROTTLE_REASONS{$sel}[$w]) * 1"}},
	{"thermal_throttle", "time throttled by temperature", []string{"rate(DCGM_FI_DEV_GPU_THERMAL_THROTTLE_SECONDS_TOTAL{$sel}[$w]) * 100", "rate(DCGM_FI_DEV_THERMAL_VIOLATION{$sel}[$w]) / 1e9 * 100"}},
	{"power_throttle", "time throttled by power", []string{"rate(DCGM_FI_DEV_GPU_POWER_THROTTLE_SECONDS_TOTAL{$sel}[$w]) * 100", "rate(DCGM_FI_DEV_POWER_VIOLATION{$sel}[$w]) / 1e9 * 100"}},
	{"pcie_rx", "PCIe receive rate", []string{"avg_over_time(DCGM_FI_PROF_PCIE_RX_BYTES_PER_SECOND{$sel}[$w]) / 1e6", "avg_over_time(DCGM_FI_PROF_PCIE_RX_BYTES{$sel}[$w]) / 1e6"}},
	{"pcie_tx", "PCIe transmit rate", []string{"avg_over_time(DCGM_FI_PROF_PCIE_TX_BYTES_PER_SECOND{$sel}[$w]) / 1e6", "avg_over_time(DCGM_FI_PROF_PCIE_TX_BYTES{$sel}[$w]) / 1e6"}},
	{"xid", "driver errors (XID)", []string{"last_over_time(DCGM_FI_DEV_XID_ERROR{$sel}[$w]) * 1", "last_over_time(DCGM_FI_DEV_XID_ERRORS{$sel}[$w]) * 1"}},
	// Newer exporters put the code in labels too, which would start a new series.
	{"xid_changed", "time of driver errors", []string{"max without (err_code, err_msg) (last_over_time(DCGM_FI_DEV_XID_ERROR{$sel}[$w])) != bool max without (err_code, err_msg) (last_over_time(DCGM_FI_DEV_XID_ERROR{$sel}[$w] offset $w))", "max without (err_code, err_msg) (last_over_time(DCGM_FI_DEV_XID_ERRORS{$sel}[$w])) != bool max without (err_code, err_msg) (last_over_time(DCGM_FI_DEV_XID_ERRORS{$sel}[$w] offset $w))"}},
	{"pcie_gen", "PCIe link generation", []string{"max_over_time(DCGM_FI_DEV_PCIE_LINK_GEN{$sel}[$w]) * 1"}},
	{"pcie_width", "PCIe link width", []string{"last_over_time(DCGM_FI_DEV_PCIE_LINK_WIDTH{$sel}[$w]) * 1"}},
	{"pcie_max_gen", "maximum PCIe link generation", []string{"last_over_time(DCGM_FI_DEV_PCIE_MAX_LINK_GEN{$sel}[$w]) * 1"}},
	{"pcie_max_width", "maximum PCIe link width", []string{"last_over_time(DCGM_FI_DEV_PCIE_MAX_LINK_WIDTH{$sel}[$w]) * 1"}},
	{"ecc", "uncorrectable ECC errors", []string{"last_over_time(DCGM_FI_DEV_ECC_DBE_VOL_TOTAL{$sel}[$w]) * 1"}},
	{"row_remap_failed", "row remap failures", []string{"last_over_time(DCGM_FI_DEV_ROW_REMAP_FAILED{$sel}[$w]) * 1", "last_over_time(DCGM_FI_DEV_ROW_REMAP_FAILURE{$sel}[$w]) * 1"}},
}

// containerSignals reads cAdvisor metrics, from the kubelet or standalone.
var containerSignals = []signal{
	{"cpu", "container CPU", []string{"sum by (" + containerLabels + ") (rate(container_cpu_usage_seconds_total{$sel}[$w]))"}},
	{"cpu_limit", "container CPU limit", []string{"max by (" + containerLabels + ") (container_spec_cpu_quota{$sel} / container_spec_cpu_period{$sel})"}},
	{"cpu_throttled", "container CPU throttling", []string{"100 * sum by (" + containerLabels + ") (increase(container_cpu_cfs_throttled_periods_total{$sel}[$w])) / sum by (" + containerLabels + ") (increase(container_cpu_cfs_periods_total{$sel}[$w]))"}},
	{"memory", "container memory", []string{"max by (" + containerLabels + ") (container_memory_working_set_bytes{$sel}) / 1048576"}},
	{"memory_limit", "container memory limit", []string{"max by (" + containerLabels + ") (container_spec_memory_limit_bytes{$sel}) / 1048576"}},
	{"oom", "container OOM kills", []string{"sum by (" + containerLabels + ") (increase(container_oom_events_total{$sel}[$w]))"}},
	{"disk_read", "container disk reads", []string{"sum by (" + containerLabels + ") (rate(container_fs_reads_bytes_total{$sel}[$w])) / 1e6"}},
}

const containerLabels = "namespace, pod, container, name, node, instance"

const serverLabels = "namespace, pod, container, instance, job, model_name"

func bySum(e string) string { return "sum by (" + serverLabels + ") (" + e + ")" }
func byMax(e string) string { return "max by (" + serverLabels + ") (" + e + ")" }

func quantile(q, metric string) string {
	return "1000 * histogram_quantile(" + q + ", sum by (le, " + serverLabels + ") (rate(" + metric + "_bucket{$sel}[$w])))"
}

// serverSignals reads the metrics of each inference engine. vLLM renamed its
// KV cache and inter-token metrics, so both spellings are accepted. SGLang
// repeats queue sizes per priority; priority="" is the total.
var serverSignals = map[string][]signal{
	"vllm": {
		{"running", "requests running", []string{bySum("avg_over_time(vllm:num_requests_running{$sel}[$w])")}},
		{"waiting", "requests waiting", []string{bySum("avg_over_time(vllm:num_requests_waiting{$sel}[$w])")}},
		{"waiting_max", "peak requests waiting", []string{bySum("max_over_time(vllm:num_requests_waiting{$sel}[$w])")}},
		{"kv_cache", "KV cache use", []string{"100 * " + byMax("avg_over_time(vllm:kv_cache_usage_perc{$sel}[$w])"), "100 * " + byMax("avg_over_time(vllm:gpu_cache_usage_perc{$sel}[$w])")}},
		{"preemptions", "preemptions", []string{"60 * " + bySum("rate(vllm:num_preemptions_total{$sel}[$w])")}},
		{"requests", "request rate", []string{bySum("rate(vllm:request_success_total{$sel}[$w])")}},
		{"prompt_tokens", "prompt token rate", []string{bySum("rate(vllm:prompt_tokens_total{$sel}[$w])")}},
		{"output_tokens", "output token rate", []string{bySum("rate(vllm:generation_tokens_total{$sel}[$w])")}},
		{"ttft_p50", "time to first token, median", []string{quantile("0.5", "vllm:time_to_first_token_seconds")}},
		{"ttft_p95", "time to first token, p95", []string{quantile("0.95", "vllm:time_to_first_token_seconds")}},
		{"itl_p95", "inter-token latency, p95", []string{quantile("0.95", "vllm:inter_token_latency_seconds"), quantile("0.95", "vllm:time_per_output_token_seconds")}},
		{"queue_p95", "queue time, p95", []string{quantile("0.95", "vllm:request_queue_time_seconds")}},
		{"e2e_p95", "request latency, p95", []string{quantile("0.95", "vllm:e2e_request_latency_seconds")}},
	},
	"sglang": {
		{"running", "requests running", []string{bySum(`avg_over_time(sglang:num_running_reqs{priority="",$sel}[$w])`)}},
		{"waiting", "requests waiting", []string{bySum(`avg_over_time(sglang:num_queue_reqs{priority="",$sel}[$w])`)}},
		{"waiting_max", "peak requests waiting", []string{bySum(`max_over_time(sglang:num_queue_reqs{priority="",$sel}[$w])`)}},
		{"kv_cache", "KV cache use", []string{"100 * " + byMax("avg_over_time(sglang:token_usage{$sel}[$w])")}},
		{"preemptions", "preemptions", []string{"60 * " + bySum("rate(sglang:num_retracted_requests_total{$sel}[$w])")}},
		{"requests", "request rate", []string{bySum("rate(sglang:num_requests_total{$sel}[$w])")}},
		{"prompt_tokens", "prompt token rate", []string{bySum("rate(sglang:prompt_tokens_total{$sel}[$w])")}},
		{"output_tokens", "output token rate", []string{bySum("rate(sglang:generation_tokens_total{$sel}[$w])")}},
		{"ttft_p50", "time to first token, median", []string{quantile("0.5", "sglang:time_to_first_token_seconds")}},
		{"ttft_p95", "time to first token, p95", []string{quantile("0.95", "sglang:time_to_first_token_seconds")}},
		{"itl_p95", "inter-token latency, p95", []string{quantile("0.95", "sglang:inter_token_latency_seconds")}},
		{"queue_p95", "queue time, p95", []string{quantile("0.95", "sglang:queue_time_seconds")}},
		{"e2e_p95", "request latency, p95", []string{quantile("0.95", "sglang:e2e_request_latency_seconds")}},
	},
}
