//go:build e2e

package e2e

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

// TestTimings reports, for each tool, the median time, the Prometheus
// requests per call and the size of the answer. Run it with -v. Set
// GPU_MCP_E2E_DUMP to a directory to keep the answers for comparison.
func TestTimings(t *testing.T) {
	target := os.Getenv("GPU_MCP_E2E_PROMETHEUS")
	if target == "" {
		target = "http://localhost:9090"
	}
	u, err := url.Parse(target)
	if err != nil {
		t.Fatal(err)
	}
	proxy := httputil.NewSingleHostReverseProxy(u)
	var requests, delay atomic.Int64
	go func() {
		_ = http.ListenAndServe("127.0.0.1:19090", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			requests.Add(1)
			time.Sleep(time.Duration(delay.Load()))
			proxy.ServeHTTP(w, r)
		}))
	}()
	t.Setenv("GPU_MCP_E2E_PROMETHEUS", "http://127.0.0.1:19090")
	s := start(t)
	for i, c := range []struct {
		tool string
		args map[string]any
	}{
		{"diagnose_gpu_bottleneck", nil}, {"get_gpu_status", nil}, {"list_gpu_processes", nil}, {"get_container_usage", nil},
		{"get_model_serving_metrics", nil}, {"get_metric_history", map[string]any{"metric": "gpu_util"}},
		{"get_metric_history", map[string]any{"metric": "ttft_p95"}}, {"check_telemetry", nil},
	} {
		line := fmt.Sprintf("%-26s", c.tool)
		var size int
		var n int64
		for _, d := range []time.Duration{0, 40 * time.Millisecond} {
			delay.Store(int64(d))
			var times []time.Duration
			for range 7 {
				requests.Store(0)
				begin := time.Now()
				r, err := s.CallTool(t.Context(), &mcp.CallToolParams{Name: c.tool, Arguments: c.args})
				times = append(times, time.Since(begin))
				if err != nil || r.IsError {
					t.Fatalf("%s: %v %+v", c.tool, err, r)
				}
				b, _ := json.Marshal(r.StructuredContent)
				size, n = len(b), max(n, requests.Load())
				if d == 0 && os.Getenv("GPU_MCP_E2E_DUMP") != "" {
					_ = os.WriteFile(fmt.Sprintf("%s/%d-%s.json", os.Getenv("GPU_MCP_E2E_DUMP"), i, c.tool), b, 0o644)
				}
			}
			slices.Sort(times)
			line += fmt.Sprintf("  +%-4v %6.0f ms", d, float64(times[3].Microseconds())/1000)
		}
		if n > 10 {
			t.Errorf("%s sends %d requests; combine them", c.tool, n)
		}
		t.Logf("%s  %3d requests  %5d bytes", line, n, size)
	}
}
