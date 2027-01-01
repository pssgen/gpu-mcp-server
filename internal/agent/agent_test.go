package agent

import (
	"bytes"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/pssgen/gpu-mcp-server/internal/config"
	"github.com/pssgen/gpu-mcp-server/internal/server"
	"github.com/pssgen/gpu-mcp-server/internal/telemetry"
)

const secret = "test-key-123"

type reply struct {
	status int
	body   string
}

func ok(body string) reply { return reply{200, body} }

type result struct {
	report, progress string
	requests         []string
	auth             []string
	err              error
}

// investigate runs the agent against a scripted service.
func investigate(t *testing.T, anthropic bool, replies ...reply) (r result) {
	t.Helper()
	retryDelay = time.Millisecond
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		b, _ := io.ReadAll(req.Body)
		r.requests = append(r.requests, string(b))
		r.auth = append(r.auth, req.Header.Get("Authorization")+req.Header.Get("X-Api-Key"))
		next := replies[min(len(r.requests), len(replies))-1]
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(next.status)
		_, _ = io.WriteString(w, next.body)
	}))
	defer api.Close()
	var m *Model
	if anthropic {
		t.Setenv("ANTHROPIC_BASE_URL", api.URL)
		t.Setenv("ANTHROPIC_API_KEY", secret)
		m, r.err = NewModel(t.Context(), "anthropic/some-model", "", "")
	} else {
		t.Setenv("AI_API_KEY", secret)
		m, r.err = NewModel(t.Context(), "org/some-model", api.URL+"/", "")
	}
	if r.err != nil {
		t.Fatal(r.err)
	}
	prom := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		result := ""
		if strings.Contains(req.FormValue("query"), "DCGM_FI_DEV_GPU_UTIL{") {
			result = `{"metric":{"UUID":"GPU-1","gpu":"0","Hostname":"node-a","gpu_mcp_signal":"util"},"value":[1,"71.4"]}`
		}
		_, _ = io.WriteString(w, `{"status":"success","data":{"resultType":"vector","result":[`+result+`]}}`)
	}))
	defer prom.Close()
	p, err := telemetry.NewProm(prom.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	s := server.New(&telemetry.Collector{Prom: p}, config.Config{}, "test", slog.New(slog.DiscardHandler))
	var log bytes.Buffer
	r.report, r.err = Run(t.Context(), m, s, "why slow?", &log)
	r.progress = log.String()
	return r
}

func chat(finish, message string) reply {
	return ok(`{"choices":[{"finish_reason":"` + finish + `","message":` + message + `}]}`)
}

func anthropicMessage(stop, content string) reply {
	return ok(`{"id":"msg_1","type":"message","role":"assistant","model":"some-model","stop_reason":"` + stop +
		`","content":[` + content + `],"usage":{"input_tokens":1,"output_tokens":1}}`)
}

var (
	chatTools = chat("tool_calls", `{"role":"assistant","content":null,"annotations":[],"reasoning_content":"hidden thoughts",
		"tool_calls":[{"id":"call_1","type":"function","extra_content":{"google":{"thought_signature":"sig-1"}},"function":{"name":"get_gpu_status","arguments":"{}"}}]}`)
	chatAnswer = chat("stop", `{"role":"assistant","content":"**Verdict**: node-a is healthy."}`)
	generic    = `To fix your GPU, follow these 3 steps: 1. Enable metrics on port 8080. 2. Check the main container.`

	anthropicTools  = anthropicMessage("tool_use", `{"type":"tool_use","id":"call_1","name":"get_gpu_status","input":{}}`)
	anthropicAnswer = anthropicMessage("end_turn", `{"type":"text","text":"**Verdict**: node-a is healthy."}`)
)

func TestInvestigation(t *testing.T) {
	for name, r := range map[string]result{
		"chat":      investigate(t, false, chatTools, chatAnswer),
		"anthropic": investigate(t, true, anthropicTools, anthropicAnswer),
	} {
		if r.err != nil {
			t.Errorf("%s: %v", name, r.err)
			continue
		}
		if r.report != "**Verdict**: node-a is healthy." || !strings.Contains(r.progress, "get_gpu_status") {
			t.Errorf("%s: report = %q, progress = %q", name, r.report, r.progress)
		}
		if !strings.Contains(r.requests[0], "why slow?") || !strings.Contains(r.requests[0], "diagnose_gpu_bottleneck") || !strings.Contains(r.requests[0], "some-model") {
			t.Errorf("%s: incomplete first request: %s", name, r.requests[0])
		}
		// The MCP tool really ran, and its result went back to the model.
		if len(r.requests) != 2 || !strings.Contains(r.requests[1], "call_1") || !strings.Contains(r.requests[1], "71.4") {
			t.Errorf("%s: the second request lacks the tool result", name)
		}
		if !strings.Contains(r.auth[0], secret) {
			t.Errorf("%s: the key was not sent", name)
		}
	}
}

// Gemini and DeepSeek reject a request that drops this state; stricter
// services reject fields they do not know.
func TestReasoningStateGoesBack(t *testing.T) {
	r := investigate(t, false, chatTools, chatAnswer)
	if !strings.Contains(r.requests[1], "sig-1") || !strings.Contains(r.requests[1], "hidden thoughts") || strings.Contains(r.requests[1], "annotations") {
		t.Errorf("second request = %s", r.requests[1])
	}
	if !strings.Contains(r.requests[0], `"properties":{}`) {
		t.Error("tools without input need an empty properties object")
	}
}

func TestRejectedAnswers(t *testing.T) {
	toolAsText := chat("stop", `{"role":"assistant","content":"{\"name\": \"diagnose_gpu_bottleneck\"}"}`)
	for name, tc := range map[string]struct {
		r    result
		want string
	}{
		"chat, no tool used":       {investigate(t, false, toolAsText), "cites nothing"},
		"chat, generic advice":     {investigate(t, false, chatTools, chat("stop", `{"content":"`+generic+`"}`)), "cites nothing"},
		"chat, never finishes":     {investigate(t, false, chatTools), "not finished after 20"},
		"chat, empty":              {investigate(t, false, chatTools, chat("stop", `{"content":""}`)), "no answer"},
		"anthropic, generic":       {investigate(t, true, anthropicMessage("end_turn", `{"type":"text","text":"`+generic+`"}`)), "cites nothing"},
		"anthropic, never finish":  {investigate(t, true, anthropicTools), "not finished after 20"},
		"anthropic, refusal":       {investigate(t, true, anthropicMessage("refusal", "")), "declined"},
		"chat, bad key":            {investigate(t, false, reply{401, `{"error":{"message":"bad key ` + secret + ` or test-k***123."}}`}), "key was rejected; check AI_API_KEY"},
		"anthropic, bad key":       {investigate(t, true, reply{401, `{"error":{"message":"bad key ` + secret + `"}}`}), "key was rejected; check ANTHROPIC_API_KEY"},
		"chat, unknown model":      {investigate(t, false, reply{404, `{"error":"no such model"}`}), "no such model"},
		"chat, not an API address": {investigate(t, false, ok("<html>")), "check the address"},
	} {
		if tc.r.err == nil || !strings.Contains(tc.r.err.Error(), tc.want) {
			t.Errorf("%s: err = %v, report = %q", name, tc.r.err, tc.r.report)
		} else if strings.Contains(tc.r.err.Error(), secret) || strings.Contains(tc.r.err.Error(), "test-k") || strings.Contains(tc.r.progress, secret) {
			t.Errorf("%s: the API key leaked: %v", name, tc.r.err)
		}
	}
}

func TestEvidence(t *testing.T) {
	var e evidence
	e.add(&mcp.CallToolResult{StructuredContent: map[string]any{"gpus": []any{map[string]any{"node": "gpu-node-7", "util_pct": 98.52, "index": "0", "power_w": 100.0}},
		"findings": []any{map[string]any{"evidence": []any{"temperature 91 C"}}}}})
	for text, want := range map[string]bool{
		"GPU-Node-7 is fine": true, "It runs at 98.52% and 91 C": true, "99% busy at 91 C": true,
		"an A100 runs at 91 C": false, "only 99 is not enough": false,
		"GPU 0 is fine": false, generic: false, "": false,
	} {
		if got := e.supports(text, "Is it slow?"); got != want {
			t.Errorf("%q: %v, want %v", text, got, want)
		}
	}
}

// Repeating the question is not evidence.
func TestEvidenceIgnoresQuestion(t *testing.T) {
	var e evidence
	e.add(&mcp.CallToolResult{StructuredContent: map[string]any{"node": "gpu-node-7", "util_pct": 98.0, "temperature_c": 91.0}})
	q := "Why is gpu-node-7 at 98% and 91 C?"
	if e.supports("gpu-node-7 is at 98% and 91 C because of its load.", q) {
		t.Error("an echo of the question was accepted")
	}
}

// Without data, no question may reach the provider.
func TestNoTelemetry(t *testing.T) {
	s := server.New(&telemetry.Collector{}, config.Config{}, "test", slog.New(slog.DiscardHandler))
	m := &Model{provider: provider{"custom", "http://127.0.0.1:1", ""}, name: "m"}
	if _, err := Run(t.Context(), m, s, "", io.Discard); err == nil || !strings.Contains(err.Error(), "no telemetry source") {
		t.Errorf("err = %v", err)
	}
}

func TestRetries(t *testing.T) {
	r := investigate(t, false, reply{429, `{}`}, reply{503, `{}`}, chatTools, chatAnswer)
	if r.err != nil || len(r.requests) != 4 {
		t.Errorf("err = %v after %d requests", r.err, len(r.requests))
	}
}

func TestPlainText(t *testing.T) {
	for raw, want := range map[string]string{
		`"<think>hm</think>\nfine"`:                        "\nfine",
		`[{"type":"thinking"},{"type":"text","text":"a"}]`: "a",
		`null`: "",
	} {
		if got := plainText([]byte(raw)); got != want {
			t.Errorf("%s: %q, want %q", raw, got, want)
		}
	}
}

func TestNewModel(t *testing.T) {
	for _, p := range providers {
		if p.keyEnv != "" {
			t.Setenv(p.keyEnv, "")
		}
	}
	file := filepath.Join(t.TempDir(), "key")
	if err := os.WriteFile(file, []byte("from-file\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	m, err := NewModel(t.Context(), "openrouter/org/model", "", file)
	if err != nil || m.name != "org/model" || m.key != "from-file" || m.String() != "openrouter/org/model" {
		t.Errorf("model = %v, err = %v", m, err)
	}
	t.Setenv("OPENAI_API_KEY", secret)
	if m, err = NewModel(t.Context(), "openai/x", "http://elsewhere/v1", ""); err != nil || m.key != "" {
		t.Errorf("a provider's key must not go to a custom address: %v", err)
	}
	for spec, want := range map[string]string{"gpt": "provider/model", "nope/x": "ollama", "groq/x": "GROQ_API_KEY", "anthropic": "model name"} {
		if _, err := NewModel(t.Context(), spec, "", ""); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: err = %v", spec, err)
		}
	}
}
