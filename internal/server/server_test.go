package server

import (
	"log/slog"
	"strings"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/pssgen/gpu-mcp-server/internal/config"
	"github.com/pssgen/gpu-mcp-server/internal/telemetry"
)

func connect(t *testing.T, cfg config.Config) *mcp.ClientSession {
	t.Helper()
	cfg.RequestTimeout = 5 * time.Second
	p, err := telemetry.NewProm("http://127.0.0.1:1", "")
	if err != nil {
		t.Fatal(err)
	}
	ct, st := mcp.NewInMemoryTransports()
	if _, err := New(&telemetry.Collector{Prom: p}, cfg, "test", slog.New(slog.DiscardHandler)).Connect(t.Context(), st, nil); err != nil {
		t.Fatal(err)
	}
	c, err := mcp.NewClient(&mcp.Implementation{Name: "test"}, nil).Connect(t.Context(), ct, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

func TestToolList(t *testing.T) {
	for _, promql := range []bool{false, true} {
		found := false
		for tool, err := range connect(t, config.Config{EnablePromQL: promql}).Tools(t.Context(), nil) {
			if err != nil {
				t.Fatal(err)
			}
			if !tool.Annotations.ReadOnlyHint {
				t.Errorf("%s is not marked read-only", tool.Name)
			}
			found = found || tool.Name == "query_prometheus"
		}
		if found != promql {
			t.Errorf("enable-promql=%v, but query_prometheus listed=%v", promql, found)
		}
	}
}

func TestToolErrors(t *testing.T) {
	c := connect(t, config.Config{})
	for name, tc := range map[string]struct {
		tool string
		args map[string]any
		want string
	}{
		"bad window":     {"get_gpu_status", map[string]any{"window": "soon"}, "invalid window"},
		"long window":    {"get_gpu_status", map[string]any{"window": "30d"}, "between 1m and 1d"},
		"unknown metric": {"get_metric_history", map[string]any{"metric": "nope"}, "gpu_util"},
		"wrong filter":   {"get_metric_history", map[string]any{"metric": "gpu_util", "pod": "p"}, "filter by gpu or node"},
		"no nvidia-smi":  {"list_gpu_processes", nil, "needs nvidia-smi"},
		"prometheus off": {"diagnose_gpu_bottleneck", nil, "prometheus query failed"},
	} {
		r, err := c.CallTool(t.Context(), &mcp.CallToolParams{Name: tc.tool, Arguments: tc.args})
		text := ""
		if err != nil {
			text = err.Error()
		} else if r.IsError {
			text = r.Content[0].(*mcp.TextContent).Text
		}
		if !strings.Contains(text, tc.want) {
			t.Errorf("%s: got %q, want it to contain %q", name, text, tc.want)
		}
	}
}

func TestPrompt(t *testing.T) {
	r, err := connect(t, config.Config{}).GetPrompt(t.Context(), &mcp.GetPromptParams{Name: "investigate_gpus", Arguments: map[string]string{"question": "why slow?"}})
	if err != nil {
		t.Fatal(err)
	}
	if text := r.Messages[0].Content.(*mcp.TextContent).Text; !strings.Contains(text, "why slow?") {
		t.Errorf("prompt = %q", text)
	}
}
