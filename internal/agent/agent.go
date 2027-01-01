// Package agent lets a language model investigate GPU problems with this
// server's own MCP tools.
package agent

import (
	"context"
	"errors"
	"fmt"
	"io"
	"strings"
	"sync"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/pssgen/gpu-mcp-server/internal/server"
)

// maxTurns bounds the model calls of one investigation.
const maxTurns = 20

// errTurns is returned by a backend that is still calling tools at the limit.
var errTurns = fmt.Errorf("the investigation was not finished after %d model calls; ask a narrower question or try a stronger model", maxTurns)

// task is what a backend works on.
type task struct {
	system   string
	question string
	tools    []*mcp.Tool
	session  *mcp.ClientSession
}

// Run connects to s like any MCP client, lets the model call its tools until
// it has an answer, and returns the report. Each tool call is written to
// progress as it happens.
func Run(ctx context.Context, m *Model, s *mcp.Server, question string, progress io.Writer) (string, error) {
	clientSide, serverSide := mcp.NewInMemoryTransports()
	if _, err := s.Connect(ctx, serverSide, nil); err != nil {
		return "", err
	}
	client := mcp.NewClient(&mcp.Implementation{Name: "gpu-diagnosis-agent"}, nil)
	// Watching the session here covers every backend.
	var seen evidence
	var mu sync.Mutex
	client.AddSendingMiddleware(func(next mcp.MethodHandler) mcp.MethodHandler {
		return func(ctx context.Context, method string, req mcp.Request) (mcp.Result, error) {
			if call, ok := req.GetParams().(*mcp.CallToolParams); ok {
				mu.Lock()
				fmt.Fprintf(progress, "  reading %s\n", call.Name)
				mu.Unlock()
			}
			res, err := next(ctx, method, req)
			if r, ok := res.(*mcp.CallToolResult); ok && err == nil {
				seen.add(r)
			}
			return res, err
		}
	})
	session, err := client.Connect(ctx, clientSide, nil)
	if err != nil {
		return "", err
	}
	defer session.Close()
	// Start from the full diagnosis, so that even a weak model works on real
	// data, and nothing is sent anywhere if there is none.
	first := runTool(ctx, session, "diagnose_gpu_bottleneck", nil)
	if problem, failed := strings.CutPrefix(first, toolError); failed {
		return "", errors.New(problem)
	}
	t := task{system: server.Playbook + "\n\n" + server.Instructions, session: session,
		question: server.Question(question) + "\n\nStep 1 is done. diagnose_gpu_bottleneck returned this data for all GPUs:\n" + first}
	for tool, err := range session.Tools(ctx, nil) {
		if err != nil {
			return "", err
		}
		t.tools = append(t.tools, tool)
	}

	text, err := m.investigate(ctx, t)
	if err != nil {
		return "", m.scrub(err)
	}
	if text = strings.TrimSpace(text); text == "" {
		return "", errors.New("the model gave no answer")
	}
	if !seen.supports(text) {
		return "", fmt.Errorf("the answer of %s was discarded because it cites nothing from the telemetry; try a stronger model, or run diagnose without --model", m)
	}
	return text, nil
}
