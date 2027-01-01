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
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/pssgen/gpu-mcp-server/internal/server"
)

// maxTurns bounds the model calls of one investigation.
const maxTurns = 20

// firstTool runs before the model is asked anything.
const firstTool = "diagnose_gpu_bottleneck"

// errTurns is returned by a backend that is still calling tools at the limit.
var errTurns = fmt.Errorf("the investigation was not finished after %d model calls; ask a narrower question or try a stronger model", maxTurns)

// task is what a backend works on.
type task struct {
	system   string
	question string
	tools    []*mcp.Tool
	session  *mcp.ClientSession
	round    func(n int) // reports that model call n starts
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
	first := runTool(ctx, session, firstTool, nil)
	if problem, failed := strings.CutPrefix(first, toolError); failed {
		return "", errors.New(problem)
	}
	t := task{system: server.Playbook + "\n\n" + server.Instructions, session: session,
		question: server.Question(question) + "\n\nStep 1 is done. diagnose_gpu_bottleneck returned this data for all GPUs:\n" + first +
			"\n\nRead everything else you need in as few rounds as possible, with several tool calls at once. Answer directly if this data is enough."}
	started := time.Now()
	t.round = func(n int) {
		mu.Lock()
		defer mu.Unlock()
		fmt.Fprintf(progress, "  waiting for the model, round %d (%.0f s so far)\n", n, time.Since(started).Seconds())
	}
	for tool, err := range session.Tools(ctx, nil) {
		if err != nil {
			return "", err
		}
		// Its result is already in the question; offering it again only
		// tempts models into another round.
		if tool.Name != firstTool {
			t.tools = append(t.tools, tool)
		}
	}

	text, err := m.investigate(ctx, t)
	if err != nil {
		return "", m.scrub(err)
	}
	if text = strings.TrimSpace(text); text == "" {
		return "", errors.New("the model gave no answer")
	}
	if !seen.supports(text, question) {
		return "", fmt.Errorf("the answer of %s was discarded because it cites nothing from the telemetry; try a stronger model, or run diagnose without --model", m)
	}
	return text, nil
}
