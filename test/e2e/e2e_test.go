//go:build e2e

// Package e2e runs the real binary over stdio against the demo stack:
//
//	docker compose -f demo/compose.yaml up -d --build
//	go test -tags e2e -count=1 ./test/e2e
package e2e

import (
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/pssgen/gpu-mcp-server/internal/diagnose"
	"github.com/pssgen/gpu-mcp-server/internal/telemetry"
)

func start(t *testing.T, args ...string) *mcp.ClientSession {
	t.Helper()
	dir := t.TempDir()
	if out, err := exec.Command("go", "build", "-o", dir+string(filepath.Separator), "../..", "../../demo/gpusim").CombinedOutput(); err != nil {
		t.Fatalf("build: %v\n%s", err, out)
	}
	url := os.Getenv("GPU_MCP_E2E_PROMETHEUS")
	if url == "" {
		url = "http://localhost:9090"
	}
	args = append([]string{"--prometheus-url", url, "--nvidia-smi", filepath.Join(dir, "gpusim")}, args...)
	cmd := exec.Command(filepath.Join(dir, "gpu-mcp-server"), args...)
	cmd.Stderr = os.Stderr
	s, err := mcp.NewClient(&mcp.Implementation{Name: "e2e"}, nil).Connect(context.Background(), &mcp.CommandTransport{Command: cmd}, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	return s
}

func call(t *testing.T, s *mcp.ClientSession, tool string, args map[string]any, out any) {
	t.Helper()
	r, err := s.CallTool(t.Context(), &mcp.CallToolParams{Name: tool, Arguments: args})
	if err != nil {
		t.Fatalf("%s: %v", tool, err)
	}
	b, _ := json.Marshal(r.StructuredContent)
	if r.IsError {
		b, _ = json.Marshal(r.Content)
		t.Fatalf("%s failed: %s", tool, b)
	}
	if testing.Verbose() {
		t.Logf("%s %v (%d bytes)\n%s", tool, args, len(b), b)
	}
	if err := json.Unmarshal(b, out); err != nil {
		t.Fatal(err)
	}
}

func TestFleet(t *testing.T) {
	s := start(t, "--enable-promql")

	var check struct {
		Sources []telemetry.SourceStatus
		Metrics []telemetry.Coverage
	}
	// Rates and history need a few scrapes after the stack starts.
	for deadline := time.Now().Add(time.Minute); ; time.Sleep(3 * time.Second) {
		call(t, s, "check_telemetry", nil, &check)
		ready := slices.ContainsFunc(check.Metrics, func(c telemetry.Coverage) bool { return c.Signal == "time throttled by temperature" && c.Series > 0 }) &&
			slices.ContainsFunc(check.Metrics, func(c telemetry.Coverage) bool { return c.Group == "vllm" && c.Signal == "preemptions" && c.Series > 0 })
		if ready {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("the demo stack is not ready: %+v", check)
		}
	}
	for _, src := range check.Sources {
		if !src.OK {
			t.Errorf("source %s: %s", src.Name, src.Detail)
		}
	}

	var status struct{ GPUs []telemetry.GPU }
	call(t, s, "get_gpu_status", map[string]any{"window": "1m"}, &status)
	if len(status.GPUs) != 8 {
		t.Fatalf("got %d GPUs, want 8 (nvidia-smi and DCGM must merge by UUID)", len(status.GPUs))
	}
	for _, g := range status.GPUs {
		if g.UtilPct == nil || *g.UtilPct > 100 || g.MemoryTotalMiB == nil || *g.MemoryTotalMiB != 81920 {
			t.Errorf("wrong units or missing data: %+v", g)
		}
		for _, r := range g.Containers {
			if r.Namespace == "gpu-operator" {
				t.Errorf("the exporter's own pod was taken for a workload: %+v", g)
			}
		}
	}

	var d diagnose.Report
	call(t, s, "diagnose_gpu_bottleneck", map[string]any{"window": "1m"}, &d)
	got := map[string]string{}
	if len(d.Findings) != 7 {
		t.Errorf("got %d findings, want 7, with two idle GPUs", len(d.Findings))
	}
	for _, f := range d.Findings {
		got[f.ID] = f.Subject
	}
	want := map[string]bool{"kv_cache_exhausted": true, "cpu_starvation": true, "thermal_throttling": true, "idle_allocation": true, "gpu_underused": true, "xid_hardware": true}
	for id := range want {
		if got[id] == "" {
			t.Errorf("missing finding %s", id)
		}
	}
	for id, subject := range got {
		if !want[id] {
			t.Errorf("unexpected finding %s on %s", id, subject)
		}
	}

	var procs struct{ Processes []telemetry.Process }
	call(t, s, "list_gpu_processes", map[string]any{"gpu": "1"}, &procs)
	if len(procs.Processes) != 1 {
		t.Errorf("got %d processes, want 1", len(procs.Processes))
	}
	var containers struct{ Containers []telemetry.Container }
	call(t, s, "get_container_usage", map[string]any{"window": "1m"}, &containers)
	if len(containers.Containers) != 7 {
		t.Errorf("got %d containers, want the 7 that use GPUs", len(containers.Containers))
	}
	call(t, s, "get_container_usage", map[string]any{"namespace": "web", "include_non_gpu": true}, &containers)
	if len(containers.Containers) != 1 {
		t.Errorf("got %d containers in web, want 1", len(containers.Containers))
	}
	var servers struct {
		Servers []telemetry.ModelServer `json:"model_servers"`
	}
	call(t, s, "get_model_serving_metrics", map[string]any{"window": "1m"}, &servers)
	if len(servers.Servers) != 2 {
		t.Fatalf("got %d model servers, want 2", len(servers.Servers))
	}
	for _, x := range servers.Servers {
		if len(x.GPUs) != 1 || x.TTFTP95Ms == nil || x.Running == nil {
			t.Errorf("not linked to its GPU, or incomplete: %+v", x)
		}
		if x.Engine == "sglang" && *x.Running != 12 {
			t.Errorf("SGLang priorities were counted twice: %v", *x.Running)
		}
	}
	for _, metric := range []string{"gpu_util", "requests_waiting", "ttft_p95"} {
		var h telemetry.History
		call(t, s, "get_metric_history", map[string]any{"metric": metric, "window": "10m"}, &h)
		if len(h.Series) < 2 || len(h.Series[0].Points) == 0 {
			t.Errorf("%s: %+v", metric, h)
		}
		for _, x := range h.Series {
			if strings.Contains(x.Labels["workload"], "dcgm") {
				t.Errorf("%s: the exporter's own pod was taken for a workload: %v", metric, x.Labels)
			}
		}
	}
	// A node name from get_gpu_status must work as a filter for history.
	var h telemetry.History
	call(t, s, "get_metric_history", map[string]any{"metric": "gpu_temperature", "node": status.GPUs[0].Node}, &h)
	if len(h.Series) == 0 {
		t.Errorf("no history for node %q", status.GPUs[0].Node)
	}
	var rows struct{ Rows []any }
	call(t, s, "query_prometheus", map[string]any{"query": "count(up == 1)"}, &rows)
	if len(rows.Rows) != 1 {
		t.Errorf("promql returned %d rows", len(rows.Rows))
	}
}
