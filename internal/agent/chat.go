package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

const cutOff = "\n\n(The report was cut off at the model's output limit.)"

// A local model may need minutes to read its first prompt.
var httpClient = &http.Client{Timeout: 10 * time.Minute}

// retryDelay is the first pause before a request is repeated.
var retryDelay = 2 * time.Second

type chatRequest struct {
	Model    string     `json:"model"`
	Messages []any      `json:"messages"`
	Tools    []chatTool `json:"tools"`
}

type chatTool struct {
	Type     string       `json:"type"`
	Function chatFunction `json:"function"`
}

type chatFunction struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
}

type chatResponse struct {
	Choices []struct {
		FinishReason string                     `json:"finish_reason"`
		Message      map[string]json.RawMessage `json:"message"`
	} `json:"choices"`
}

// runChat investigates over the OpenAI chat completions protocol.
func (m *Model) runChat(ctx context.Context, t task) (string, error) {
	req := chatRequest{Model: m.name, Messages: []any{
		map[string]string{"role": "system", "content": t.system},
		map[string]string{"role": "user", "content": t.question},
	}}
	for _, tool := range t.tools {
		params, err := parameters(tool)
		if err != nil {
			return "", err
		}
		req.Tools = append(req.Tools, chatTool{"function", chatFunction{tool.Name, tool.Description, params}})
	}
	for n := range maxTurns {
		t.round(n + 1)
		var resp chatResponse
		if err := m.call(ctx, http.MethodPost, "/chat/completions", req, &resp); err != nil {
			return "", err
		}
		if len(resp.Choices) == 0 {
			return "", fmt.Errorf("%s returned no answer", m)
		}
		choice := resp.Choices[0]
		var calls []struct {
			ID       string `json:"id"`
			Function struct {
				Name      string          `json:"name"`
				Arguments json.RawMessage `json:"arguments"`
			} `json:"function"`
		}
		if raw := choice.Message["tool_calls"]; raw != nil {
			if err := json.Unmarshal(raw, &calls); err != nil {
				return "", fmt.Errorf("%s returned an unreadable tool call: %w", m, err)
			}
		}
		if len(calls) == 0 {
			text := plainText(choice.Message["content"])
			if text != "" && choice.FinishReason == "length" {
				text += cutOff
			}
			return text, nil
		}
		// Some services attach reasoning state to the message or its tool calls
		// and reject the next request without it, so these go back unchanged.
		echo := map[string]json.RawMessage{"role": json.RawMessage(`"assistant"`)}
		for _, k := range []string{"content", "tool_calls", "reasoning_content", "reasoning_details", "extra_content"} {
			if v, ok := choice.Message[k]; ok {
				echo[k] = v
			}
		}
		req.Messages = append(req.Messages, echo)
		results := make([]any, len(calls))
		var wg sync.WaitGroup
		for i, c := range calls {
			wg.Go(func() {
				results[i] = map[string]string{"role": "tool", "tool_call_id": c.ID, "content": runTool(ctx, t.session, c.Function.Name, c.Function.Arguments)}
			})
		}
		wg.Wait()
		req.Messages = append(req.Messages, results...)
	}
	return "", errTurns
}

// parameters returns a tool's input schema. Some services insist on
// "properties", even for a tool without input.
func parameters(tool *mcp.Tool) (map[string]any, error) {
	b, err := json.Marshal(tool.InputSchema)
	if err != nil {
		return nil, err
	}
	var schema map[string]any
	if err := json.Unmarshal(b, &schema); err != nil {
		return nil, err
	}
	if schema["properties"] == nil {
		schema["properties"] = map[string]any{}
	}
	return schema, nil
}

const toolError = "error: "

// runTool calls an MCP tool. Mistakes go back to the model as text, so that
// it can correct itself.
func runTool(ctx context.Context, s *mcp.ClientSession, name string, raw json.RawMessage) string {
	// Arguments are a string of JSON, but some servers send the object itself.
	var encoded string
	if json.Unmarshal(raw, &encoded) == nil {
		raw = json.RawMessage(encoded)
	}
	args := map[string]any{}
	if len(bytes.TrimSpace(raw)) > 0 {
		if err := json.Unmarshal(raw, &args); err != nil {
			return toolError + "the arguments are not a JSON object: " + err.Error()
		}
	}
	res, err := s.CallTool(ctx, &mcp.CallToolParams{Name: name, Arguments: args})
	if err != nil {
		return toolError + err.Error()
	}
	var out strings.Builder
	if res.IsError {
		out.WriteString(toolError)
	}
	for _, c := range res.Content {
		if text, ok := c.(*mcp.TextContent); ok {
			out.WriteString(text.Text)
		}
	}
	return out.String()
}

var thinking = regexp.MustCompile(`(?s)^\s*<think>.*?</think>`)

// plainText reads content given as a string or as a list of parts, without
// the reasoning that some local models put in front.
func plainText(raw json.RawMessage) string {
	var text string
	if json.Unmarshal(raw, &text) != nil {
		var parts []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		}
		_ = json.Unmarshal(raw, &parts)
		for _, p := range parts {
			if p.Type == "text" {
				text += p.Text
			}
		}
	}
	return thinking.ReplaceAllString(text, "")
}

func (m *Model) listModels(ctx context.Context) ([]string, error) {
	var list struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := m.call(ctx, http.MethodGet, "/models", nil, &list); err != nil {
		return nil, err
	}
	var ids []string
	for _, d := range list.Data {
		ids = append(ids, name(m)+"/"+strings.TrimPrefix(d.ID, "models/"))
	}
	slices.Sort(ids)
	return ids, nil
}

// call sends one request and repeats it after temporary failures.
func (m *Model) call(ctx context.Context, method, path string, in, out any) error {
	var body []byte
	if in != nil {
		var err error
		if body, err = json.Marshal(in); err != nil {
			return err
		}
	}
	delay := retryDelay
	for attempt := 1; ; attempt++ {
		status, wait, data, err := m.send(ctx, method, path, body)
		if err != nil {
			if m.Local() && ctx.Err() == nil {
				return fmt.Errorf("cannot reach Ollama at %s; is it running? %w", m.provider.url, err)
			}
			return fmt.Errorf("%s: %w", m, err)
		}
		if status == http.StatusOK {
			if err := json.Unmarshal(data, out); err != nil {
				return fmt.Errorf("%s did not answer with JSON; check the address: %w", m, err)
			}
			return nil
		}
		if attempt == 3 || status != http.StatusTooManyRequests && status < 500 {
			return m.statusError(status, errorText(data))
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(min(max(wait, delay), time.Minute)):
		}
		delay *= 2
	}
}

func (m *Model) send(ctx context.Context, method, path string, body []byte) (status int, wait time.Duration, data []byte, err error) {
	req, err := http.NewRequestWithContext(ctx, method, m.provider.url+path, bytes.NewReader(body))
	if err != nil {
		return 0, 0, nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if m.key != "" {
		req.Header.Set("Authorization", "Bearer "+m.key)
	}
	resp, err := httpClient.Do(req)
	if err != nil {
		return 0, 0, nil, err
	}
	defer resp.Body.Close()
	const most = 32 << 20
	data, err = io.ReadAll(io.LimitReader(resp.Body, most+1))
	if err == nil && len(data) > most {
		err = errors.New("the response is too large")
	}
	seconds, _ := strconv.Atoi(resp.Header.Get("Retry-After"))
	return resp.StatusCode, time.Duration(seconds) * time.Second, data, err
}

// errorText finds the message in an error response.
func errorText(data []byte) string {
	var obj struct {
		Error   json.RawMessage `json:"error"`
		Message string          `json:"message"`
	}
	text := string(data)
	if json.Unmarshal(data, &obj) == nil {
		var nested struct {
			Message string `json:"message"`
		}
		var plain string
		switch {
		case json.Unmarshal(obj.Error, &nested) == nil && nested.Message != "":
			text = nested.Message
		case json.Unmarshal(obj.Error, &plain) == nil && plain != "":
			text = plain
		case obj.Message != "":
			text = obj.Message
		}
	}
	if r := []rune(strings.Join(strings.Fields(text), " ")); len(r) > 300 {
		return string(r[:300]) + "..."
	} else {
		return string(r)
	}
}
