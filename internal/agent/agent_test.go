package agent

import (
	"bytes"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/anthropics/anthropic-sdk-go/v2"
	"github.com/anthropics/anthropic-sdk-go/v2/option"

	"github.com/pssgen/gpu-mcp-server/internal/config"
	"github.com/pssgen/gpu-mcp-server/internal/server"
	"github.com/pssgen/gpu-mcp-server/internal/telemetry"
)

// investigate runs the agent against a scripted Claude API and returns the
// request bodies it sent.
func investigate(t *testing.T, maxTurns int, replies ...string) (report, progress string, requests []string, err error) {
	t.Helper()
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		requests = append(requests, string(b))
		w.Header().Set("Content-Type", "application/json")
		if len(requests) > len(replies) {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		_, _ = io.WriteString(w, replies[len(requests)-1])
	}))
	defer api.Close()
	client := anthropic.NewClient(option.WithBaseURL(api.URL), option.WithAPIKey("test"), option.WithMaxRetries(0))
	s := server.New(&telemetry.Collector{}, config.Config{RequestTimeout: time.Second}, "test", slog.New(slog.DiscardHandler))
	var log bytes.Buffer
	report, err = Run(t.Context(), client, s, Options{Model: "claude-opus-5-6", Effort: "medium", MaxTurns: maxTurns, Question: "why slow?"}, &log)
	return report, log.String(), requests, err
}

func message(stop, content string) string {
	return `{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-5-6","stop_reason":"` + stop +
		`","content":[` + content + `],"usage":{"input_tokens":1,"output_tokens":1}}`
}

const (
	toolCall = `{"type":"tool_use","id":"tu_1","name":"check_telemetry","input":{}}`
	answer   = `{"type":"text","text":"**Verdict**: no sources."}`
)

func TestInvestigation(t *testing.T) {
	report, progress, requests, err := investigate(t, 5, message("tool_use", toolCall), message("end_turn", answer))
	if err != nil {
		t.Fatal(err)
	}
	if report != "**Verdict**: no sources." || !strings.Contains(progress, "check_telemetry") {
		t.Errorf("report = %q, progress = %q", report, progress)
	}
	var first struct {
		Tools []struct{ Name string }
	}
	if err := json.Unmarshal([]byte(requests[0]), &first); err != nil || len(first.Tools) != 7 {
		t.Errorf("tools = %v, err = %v", first.Tools, err)
	}
	if !strings.Contains(requests[0], "why slow?") {
		t.Error("the question was not sent")
	}
	// The MCP tool really ran, and its result went back to the model.
	if len(requests) != 2 || !strings.Contains(requests[1], "tu_1") || !strings.Contains(requests[1], "not found on this host") {
		t.Errorf("second request lacks the tool result: %s", requests[len(requests)-1])
	}
}

func TestUnfinishedInvestigations(t *testing.T) {
	for name, tc := range map[string]struct {
		reply, want string
	}{
		"out of turns": {message("tool_use", toolCall), "--max-turns"},
		"refusal":      {message("refusal", ""), "declined"},
		"empty":        {message("end_turn", ""), "no answer"},
		"no evidence":  {message("end_turn", answer), "without reading any telemetry"},
	} {
		if _, _, _, err := investigate(t, 1, tc.reply); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}
