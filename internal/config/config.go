// Package config parses the command line.
package config

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"net/url"
	"os/exec"
	"strings"
	"time"
)

// Config holds the options of both commands.
type Config struct {
	NvidiaSMI           string // "" when nvidia-smi is not used
	ProcRoot            string
	PrometheusURL       string
	PrometheusTokenFile string
	EnablePromQL        bool
	RequestTimeout      time.Duration
	ShowVersion         bool

	// Diagnose selects the agent command; the rest applies only to it.
	Diagnose bool
	Model    string
	Effort   string
	MaxTurns int
	Question string
}

const usage = `Usage:
  gpu-mcp-server [flags]                      serve MCP over stdio
  gpu-mcp-server diagnose [flags] [question]  let Claude investigate and print a report

Flags:
`

// Parse reads args, which exclude the program name.
func Parse(args []string, out io.Writer) (Config, error) {
	var c Config
	if len(args) > 0 && args[0] == "diagnose" {
		c.Diagnose, args = true, args[1:]
	}
	fs := flag.NewFlagSet("gpu-mcp-server", flag.ContinueOnError)
	fs.SetOutput(out)
	fs.Usage = func() {
		fmt.Fprint(out, usage)
		fs.PrintDefaults()
	}
	fs.StringVar(&c.NvidiaSMI, "nvidia-smi", "auto", `nvidia-smi binary; "auto" looks in PATH, "off" disables it`)
	fs.StringVar(&c.ProcRoot, "procfs", "/proc", "procfs of the host, used to find the container of a GPU process")
	fs.StringVar(&c.PrometheusURL, "prometheus-url", "", "base URL of Prometheus or a compatible API")
	fs.StringVar(&c.PrometheusTokenFile, "prometheus-token-file", "", "file with a bearer token for Prometheus")
	fs.BoolVar(&c.EnablePromQL, "enable-promql", false, "add a tool that runs any PromQL query, which can read every metric in Prometheus")
	fs.DurationVar(&c.RequestTimeout, "request-timeout", 30*time.Second, "time limit for one tool call")
	fs.BoolVar(&c.ShowVersion, "version", false, "print the version and exit")
	if c.Diagnose {
		fs.StringVar(&c.Model, "model", "claude-opus-5-6", "Claude model")
		fs.StringVar(&c.Effort, "effort", "medium", "how hard the model works: low, medium, high, xhigh or max")
		fs.IntVar(&c.MaxTurns, "max-turns", 20, "most model calls in one investigation")
	}
	if err := fs.Parse(args); err != nil {
		return c, err
	}
	if c.ShowVersion {
		return c, nil
	}
	c.Question = strings.Join(fs.Args(), " ")
	if !c.Diagnose && c.Question != "" {
		return c, fmt.Errorf("unexpected arguments: %s", c.Question)
	}
	if c.Diagnose && c.MaxTurns < 1 {
		return c, errors.New("--max-turns must be at least 1")
	}
	if c.RequestTimeout <= 0 {
		return c, errors.New("--request-timeout must be positive")
	}
	if c.PrometheusURL != "" {
		u, err := url.Parse(c.PrometheusURL)
		if err != nil || u.Host == "" || u.Scheme != "http" && u.Scheme != "https" {
			return c, errors.New("--prometheus-url must be an http or https URL")
		}
	} else if c.EnablePromQL || c.PrometheusTokenFile != "" {
		return c, errors.New("--enable-promql and --prometheus-token-file need --prometheus-url")
	}
	switch c.NvidiaSMI {
	case "off", "":
		c.NvidiaSMI = ""
	case "auto":
		c.NvidiaSMI, _ = exec.LookPath("nvidia-smi")
	default:
		path, err := exec.LookPath(c.NvidiaSMI)
		if err != nil {
			return c, fmt.Errorf("--nvidia-smi: %w", err)
		}
		c.NvidiaSMI = path
	}
	return c, nil
}
