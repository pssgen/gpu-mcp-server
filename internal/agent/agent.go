// Package agent lets Claude investigate GPU problems with this server's own
// MCP tools.
package agent

import (
	"context"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/anthropics/anthropic-sdk-go/v2"
	anthropicmcp "github.com/anthropics/anthropic-sdk-go/v2/mcp"
	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/pssgen/gpu-mcp-server/internal/server"
)

// Options configure one investigation.
type Options struct {
	Model    string
	Effort   string
	MaxTurns int
	Question string
}

// Run connects to s like any MCP client, lets the model call its tools until
// it has an answer, and returns the report. Each tool call is written to
// progress as it happens.
func Run(ctx context.Context, client anthropic.Client, s *mcp.Server, o Options, progress io.Writer) (string, error) {
	clientSide, serverSide := mcp.NewInMemoryTransports()
	if _, err := s.Connect(ctx, serverSide, nil); err != nil {
		return "", err
	}
	session, err := mcp.NewClient(&mcp.Implementation{Name: "gpu-diagnosis-agent"}, nil).Connect(ctx, clientSide, nil)
	if err != nil {
		return "", err
	}
	defer session.Close()
	var tools []anthropic.BetaTool
	for tool, err := range session.Tools(ctx, nil) {
		if err != nil {
			return "", err
		}
		t, err := anthropicmcp.NewBetaTool(tool, session)
		if err != nil {
			return "", err
		}
		tools = append(tools, t)
	}

	runner := client.Beta.Messages.NewToolRunner(tools, anthropic.BetaToolRunnerParams{
		BetaMessageNewParams: anthropic.BetaMessageNewParams{
			Model:        o.Model,
			MaxTokens:    16000,
			System:       []anthropic.BetaTextBlockParam{{Text: server.Playbook + "\n\n" + session.InitializeResult().Instructions}},
			Messages:     []anthropic.BetaMessageParam{anthropic.NewBetaUserMessage(anthropic.NewBetaTextBlock(server.Question(o.Question)))},
			OutputConfig: anthropic.BetaOutputConfigParam{Effort: anthropic.BetaOutputConfigEffort(o.Effort)},
			CacheControl: anthropic.NewBetaCacheControlEphemeralParam(),
			// If a safety classifier declines by mistake, another model answers.
			Fallbacks: anthropic.BetaFallbacksParamOfDefault(),
			Betas:     []anthropic.AnthropicBeta{anthropic.AnthropicBetaServerSideFallback2026_07_01},
		},
		MaxIterations: o.MaxTurns,
	})
	var last *anthropic.BetaMessage
	calls := 0
	for msg, err := range runner.All(ctx) {
		if err != nil {
			return "", explain(err)
		}
		last = msg
		for _, block := range msg.Content {
			if use, ok := block.AsAny().(anthropic.BetaToolUseBlock); ok {
				calls++
				fmt.Fprintf(progress, "-> %s %s\n", use.Name, use.JSON.Input.Raw())
			}
		}
	}
	text, err := report(last, o.MaxTurns)
	if err == nil && calls == 0 {
		return "", fmt.Errorf("the model answered without reading any telemetry, so this is not a diagnosis: %s", text)
	}
	return text, err
}

func report(msg *anthropic.BetaMessage, maxTurns int) (string, error) {
	if msg == nil {
		return "", errors.New("the model gave no answer")
	}
	switch msg.StopReason {
	case anthropic.BetaStopReasonToolUse:
		return "", fmt.Errorf("the investigation was not finished after %d turns; raise --max-turns or ask a narrower question", maxTurns)
	case anthropic.BetaStopReasonRefusal:
		return "", fmt.Errorf("the model declined the request: %s", msg.StopDetails.Explanation)
	}
	var text strings.Builder
	for _, block := range msg.Content {
		if t, ok := block.AsAny().(anthropic.BetaTextBlock); ok {
			text.WriteString(t.Text)
		}
	}
	if text.Len() == 0 {
		return "", fmt.Errorf("the model gave no answer (stop reason: %s)", msg.StopReason)
	}
	if msg.StopReason == anthropic.BetaStopReasonMaxTokens {
		text.WriteString("\n\n(The report was cut off at the output limit.)")
	}
	return text.String(), nil
}

func explain(err error) error {
	var api *anthropic.Error
	if !errors.As(err, &api) {
		return fmt.Errorf("the Claude API call failed: %w", err)
	}
	switch api.StatusCode {
	case 401, 403:
		return fmt.Errorf("the Claude API rejected the credentials; run `ant auth login` or set ANTHROPIC_API_KEY: %w", err)
	case 404:
		return fmt.Errorf("the model was not found; check --model: %w", err)
	case 429:
		return fmt.Errorf("the Claude API rate limit was reached; try again later: %w", err)
	}
	return err
}
