package agent

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/anthropics/anthropic-sdk-go/v2"
	anthropicmcp "github.com/anthropics/anthropic-sdk-go/v2/mcp"
	"github.com/anthropics/anthropic-sdk-go/v2/option"
)

func (m *Model) runAnthropic(ctx context.Context, t task) (string, error) {
	var opts []option.RequestOption
	if m.key != "" {
		opts = append(opts, option.WithAPIKey(m.key))
	}
	client := anthropic.NewClient(opts...)
	tools, err := anthropicmcp.NewBetaTools(t.tools, t.session)
	if err != nil {
		return "", err
	}
	params := anthropic.BetaMessageNewParams{
		Model:        m.name,
		MaxTokens:    16000,
		System:       []anthropic.BetaTextBlockParam{{Text: t.system}},
		Messages:     []anthropic.BetaMessageParam{anthropic.NewBetaUserMessage(anthropic.NewBetaTextBlock(t.question))},
		CacheControl: anthropic.NewBetaCacheControlEphemeralParam(),
	}
	// These models may decline a harmless request by mistake; the API can then
	// let another model answer. Others do not accept the option.
	for _, prefix := range []string{"claude-opus-5", "claude-fable-5", "claude-sonnet-5-5", "claude-sonnet-5-6"} {
		if strings.HasPrefix(m.name, prefix) {
			params.Fallbacks = anthropic.BetaFallbacksParamOfDefault()
			params.Betas = []anthropic.AnthropicBeta{anthropic.AnthropicBetaServerSideFallback2026_07_01}
			break
		}
	}
	runner := client.Beta.Messages.NewToolRunner(tools, anthropic.BetaToolRunnerParams{BetaMessageNewParams: params, MaxIterations: maxTurns})
	var msg *anthropic.BetaMessage
	for n := 1; ; n++ {
		if n <= maxTurns {
			t.round(n)
		}
		var next *anthropic.BetaMessage
		if next, err = runner.NextMessage(ctx); next == nil || err != nil {
			break
		}
		if msg = next; msg.StopReason != anthropic.BetaStopReasonToolUse && msg.StopReason != anthropic.BetaStopReasonPauseTurn {
			break
		}
	}
	if err != nil {
		var api *anthropic.Error
		if errors.As(err, &api) {
			return "", m.statusError(api.StatusCode, err.Error())
		}
		return "", fmt.Errorf("%s: %w", m, err)
	}
	if msg == nil {
		return "", nil
	}
	switch msg.StopReason {
	case anthropic.BetaStopReasonToolUse:
		return "", errTurns
	case anthropic.BetaStopReasonRefusal:
		return "", fmt.Errorf("the model declined the request: %s", msg.StopDetails.Explanation)
	}
	var text strings.Builder
	for _, block := range msg.Content {
		if b, ok := block.AsAny().(anthropic.BetaTextBlock); ok {
			text.WriteString(b.Text)
		}
	}
	if msg.StopReason == anthropic.BetaStopReasonMaxTokens {
		text.WriteString(cutOff)
	}
	return text.String(), nil
}
