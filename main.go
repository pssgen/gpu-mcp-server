// Command gpu-mcp-server lets AI agents inspect GPU infrastructure over the
// Model Context Protocol, and includes an agent that does so itself.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"
	"unicode"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/pssgen/gpu-mcp-server/internal/agent"
	"github.com/pssgen/gpu-mcp-server/internal/config"
	"github.com/pssgen/gpu-mcp-server/internal/diagnose"
	"github.com/pssgen/gpu-mcp-server/internal/server"
	"github.com/pssgen/gpu-mcp-server/internal/telemetry"
)

// version is set at build time with -ldflags "-X main.version=...".
var version = "dev"

func main() {
	err := run(os.Args[1:])
	if err != nil && !errors.Is(err, flag.ErrHelp) {
		fmt.Fprintln(os.Stderr, "gpu-mcp-server:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	cfg, err := config.Parse(args, os.Stderr)
	if err != nil {
		return err
	}
	if cfg.ShowVersion {
		fmt.Println(version)
		return nil
	}
	collector := &telemetry.Collector{}
	if cfg.NvidiaSMI != "" {
		collector.SMI = &telemetry.SMI{Path: cfg.NvidiaSMI, ProcRoot: "/proc"}
	}
	if cfg.PrometheusURL != "" {
		if collector.Prom, err = telemetry.NewProm(cfg.PrometheusURL, cfg.PrometheusTokenFile); err != nil {
			return err
		}
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	if cfg.Diagnose {
		return report(ctx, cfg, collector)
	}

	// Stdout belongs to the protocol, so every log line goes to stderr.
	log := slog.New(slog.NewJSONHandler(os.Stderr, nil))
	log.Info("starting", "version", version, "nvidia_smi", cfg.NvidiaSMI, "prometheus", cfg.PrometheusURL != "", "promql", cfg.EnablePromQL)
	if collector.SMI == nil && collector.Prom == nil {
		log.Warn(telemetry.ErrNoSource.Error())
	}
	err = server.New(collector, cfg, version, log).Run(ctx, &mcp.StdioTransport{})
	if errors.Is(err, context.Canceled) || errors.Is(err, io.EOF) {
		return nil
	}
	return err
}

// report prints the rule-based report, or an investigation by a model.
func report(ctx context.Context, cfg config.Config, c *telemetry.Collector) error {
	if c.SMI == nil && c.Prom == nil {
		return telemetry.ErrNoSource
	}
	var out strings.Builder
	if cfg.Model == "" {
		ctx, cancel := context.WithTimeout(ctx, server.Timeout)
		defer cancel()
		s, err := c.Snapshot(ctx, telemetry.Filter{Window: 5 * time.Minute})
		if err != nil {
			return err
		}
		diagnose.Analyze(s).WriteText(&out, len(s.GPUs), s.Gaps)
	} else {
		model, err := agent.NewModel(ctx, cfg.Model, cfg.BaseURL, cfg.APIKeyFile)
		if err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "Investigating with %s\n", model)
		text, err := agent.Run(ctx, model, server.New(c, cfg, version, slog.New(slog.DiscardHandler)), cfg.Question, os.Stderr)
		if err != nil {
			return err
		}
		fmt.Fprintln(os.Stderr)
		out.WriteString(text + "\n")
	}
	// Workload names reach this text, so keep control codes off the terminal.
	fmt.Print(strings.Map(func(r rune) rune {
		if unicode.IsControl(r) && r != '\n' && r != '\t' {
			return -1
		}
		return r
	}, out.String()))
	return nil
}
