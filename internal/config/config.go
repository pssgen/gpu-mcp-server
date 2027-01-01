// Package config parses the command line.
package config

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"net/url"
	"os"
	"os/exec"
	"strings"
)

// Config holds the options of both commands.
type Config struct {
	NvidiaSMI           string // "" when nvidia-smi is not used
	PrometheusURL       string
	PrometheusTokenFile string
	EnablePromQL        bool
	ShowVersion         bool

	// Diagnose selects the report command; the rest applies only to it.
	Diagnose   bool
	Model      string // "" for the rule-based report
	BaseURL    string
	APIKeyFile string
	Question   string
}

const serveUsage = `Inspect GPU infrastructure, as an MCP server or from the command line.

  gpu-mcp-server [flags]                      serve MCP over stdio
  gpu-mcp-server diagnose [flags] [question]  print a report

Flags:
`

const diagnoseUsage = `Print a report on the health and bottlenecks of your GPUs.

  gpu-mcp-server diagnose                                        fixed rules, no AI
  gpu-mcp-server diagnose --model PROVIDER/MODEL "Why so slow?"  AI investigation

Providers and the variable that holds their API key:
  openai      OPENAI_API_KEY        groq        GROQ_API_KEY
  anthropic   ANTHROPIC_API_KEY     deepseek    DEEPSEEK_API_KEY
  google      GEMINI_API_KEY        xai         XAI_API_KEY
  mistral     MISTRAL_API_KEY       openrouter  OPENROUTER_API_KEY
  ollama      no key, runs locally
Any other OpenAI-compatible service: --base-url URL --model MODEL, key in AI_API_KEY

Flags:
`

// Parse reads args, which exclude the program name.
func Parse(args []string, out io.Writer) (Config, error) {
	var c Config
	usage := serveUsage
	if len(args) > 0 && args[0] == "diagnose" {
		c.Diagnose, args, usage = true, args[1:], diagnoseUsage
	}
	fs := flag.NewFlagSet("gpu-mcp-server", flag.ContinueOnError)
	fs.SetOutput(out)
	fs.Usage = func() {
		fmt.Fprint(out, usage)
		fs.PrintDefaults()
	}
	fs.StringVar(&c.PrometheusURL, "prometheus-url", os.Getenv("PROMETHEUS_URL"), "`address` of Prometheus, or set PROMETHEUS_URL")
	fs.StringVar(&c.PrometheusTokenFile, "prometheus-token-file", "", "`file` with a bearer token for Prometheus")
	fs.StringVar(&c.NvidiaSMI, "nvidia-smi", "auto", "`path` of nvidia-smi, or \"off\"")
	if c.Diagnose {
		fs.StringVar(&c.Model, "model", os.Getenv("GPU_MCP_MODEL"), "`provider/model` that investigates, or set GPU_MCP_MODEL")
		fs.StringVar(&c.BaseURL, "base-url", "", "`address` of another OpenAI-compatible service")
		fs.StringVar(&c.APIKeyFile, "api-key-file", "", "`file` with the API key, instead of the environment")
	} else {
		fs.BoolVar(&c.EnablePromQL, "enable-promql", false, "add a tool that can read every metric in Prometheus")
		fs.BoolVar(&c.ShowVersion, "version", false, "print the version and exit")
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
	if c.Diagnose && c.Model == "" {
		switch {
		case c.Question != "":
			return c, errors.New("answering a question needs an AI model: add --model provider/model before the question, or leave out the question for the rule-based report")
		case c.BaseURL != "" || c.APIKeyFile != "":
			return c, errors.New("--base-url and --api-key-file need --model")
		}
	}
	if c.BaseURL != "" && !isHTTP(c.BaseURL) {
		return c, errors.New("--base-url must be an http or https URL")
	}
	if c.PrometheusURL != "" {
		if !isHTTP(c.PrometheusURL) {
			return c, errors.New("the Prometheus address must be an http or https URL")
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

func isHTTP(s string) bool {
	u, err := url.Parse(s)
	return err == nil && u.Host != "" && (u.Scheme == "http" || u.Scheme == "https")
}
