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
	"syscall"

	"github.com/anthropics/anthropic-sdk-go/v2"
	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/pssgen/gpu-mcp-server/internal/agent"
	"github.com/pssgen/gpu-mcp-server/internal/config"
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
		collector.SMI = &telemetry.SMI{Path: cfg.NvidiaSMI, ProcRoot: cfg.ProcRoot}
	}
	if cfg.PrometheusURL != "" {
		if collector.Prom, err = telemetry.NewProm(cfg.PrometheusURL, cfg.PrometheusTokenFile); err != nil {
			return err
		}
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	if cfg.Diagnose {
		if collector.SMI == nil && collector.Prom == nil {
			return telemetry.ErrNoSource
		}
		s := server.New(collector, cfg, version, slog.New(slog.DiscardHandler))
		report, err := agent.Run(ctx, anthropic.NewClient(), s,
			agent.Options{Model: cfg.Model, Effort: cfg.Effort, MaxTurns: cfg.MaxTurns, Question: cfg.Question}, os.Stderr)
		if err != nil {
			return err
		}
		fmt.Println(report)
		return nil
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
