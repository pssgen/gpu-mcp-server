package agent

import (
	"context"
	"errors"
	"fmt"
	"os"
	"regexp"
	"slices"
	"strings"
)

// provider is a service with a known address. All but Anthropic speak the
// OpenAI chat completions protocol.
type provider struct {
	name   string
	url    string
	keyEnv string // "" if no key is needed
}

var providers = []provider{
	{"openai", "https://api.openai.com/v1", "OPENAI_API_KEY"},
	{"anthropic", "", "ANTHROPIC_API_KEY"},
	{"google", "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"},
	{"mistral", "https://api.mistral.ai/v1", "MISTRAL_API_KEY"},
	{"groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY"},
	{"deepseek", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"},
	{"xai", "https://api.x.ai/v1", "XAI_API_KEY"},
	{"openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"},
	{"ollama", "http://localhost:11434/v1", ""},
}

// customKeyEnv holds the key for --base-url. Keys of known providers are
// never sent to a custom address.
const customKeyEnv = "AI_API_KEY"

// Model is a language model and how to reach it.
type Model struct {
	provider provider
	name     string
	key      string
}

// NewModel resolves "provider/model". With a base URL, the whole spec is the
// model's name at that OpenAI-compatible endpoint. The key comes from keyFile
// or else from the provider's environment variable.
func NewModel(ctx context.Context, spec, baseURL, keyFile string) (*Model, error) {
	m := &Model{provider: provider{"custom", strings.TrimRight(baseURL, "/"), customKeyEnv}, name: spec}
	if baseURL == "" {
		name, model, _ := strings.Cut(spec, "/")
		i := slices.IndexFunc(providers, func(p provider) bool { return p.name == name })
		if i < 0 {
			var known []string
			for _, p := range providers {
				known = append(known, p.name)
			}
			return nil, fmt.Errorf("--model must look like provider/model, where provider is one of %s; for any other OpenAI-compatible service, add --base-url", strings.Join(known, ", "))
		}
		m.provider, m.name = providers[i], model
	}
	if keyFile != "" {
		b, err := os.ReadFile(keyFile)
		if err != nil {
			return nil, fmt.Errorf("--api-key-file: %w", err)
		}
		if m.key = strings.TrimSpace(string(b)); m.key == "" {
			return nil, errors.New("--api-key-file: the file is empty")
		}
	} else if m.provider.keyEnv != "" {
		m.key = strings.TrimSpace(os.Getenv(m.provider.keyEnv))
		// Anthropic's SDK has other ways to sign in, and a custom endpoint may
		// need no key.
		if m.key == "" && baseURL == "" && name(m) != "anthropic" {
			return nil, fmt.Errorf("no API key for %s; set %s or use --api-key-file", m.provider.name, m.provider.keyEnv)
		}
	}
	if m.name == "" {
		return nil, m.scrub(m.chooseModel(ctx))
	}
	return m, nil
}

func name(m *Model) string { return m.provider.name }

// String names the model for people. It never contains the key.
func (m *Model) String() string {
	if name(m) == "custom" {
		return m.name
	}
	return name(m) + "/" + m.name
}

// Local reports whether the provider runs on this machine.
func (m *Model) Local() bool { return name(m) == "ollama" }

func (m *Model) investigate(ctx context.Context, t task) (string, error) {
	if name(m) == "anthropic" {
		return m.runAnthropic(ctx, t)
	}
	return m.runChat(ctx, t)
}

// chooseModel explains that a model name is missing, and lists the choices if
// the provider can.
func (m *Model) chooseModel(ctx context.Context) error {
	hint := fmt.Sprintf("--model needs a model name after the provider, as in %s/MODEL", name(m))
	if name(m) == "anthropic" {
		return errors.New(hint)
	}
	models, err := m.listModels(ctx)
	if err != nil {
		return fmt.Errorf("%s (listing its models failed: %w)", hint, err)
	}
	if len(models) == 0 {
		return fmt.Errorf("%s; it has no models installed", hint)
	}
	const most = 40
	if n := len(models); n > most {
		models = append(models[:most:most], fmt.Sprintf("and %d more", n-most))
	}
	return fmt.Errorf("%s. Available:\n  %s", hint, strings.Join(models, "\n  "))
}

// maskedKey matches what services print when they quote a key in part.
var maskedKey = regexp.MustCompile(`\S*\*{2,}\S*`)

// scrub removes the key from an error, in case a service echoes it, whole or
// partly masked.
func (m *Model) scrub(err error) error {
	if err == nil || m.key == "" {
		return err
	}
	text := strings.ReplaceAll(err.Error(), m.key, "[API key]")
	if text = maskedKey.ReplaceAllString(text, "[API key]"); text == err.Error() {
		return err
	}
	return errors.New(text)
}

// statusError explains an HTTP error in terms of what the user can change.
func (m *Model) statusError(status int, detail string) error {
	what := "the request failed"
	switch status {
	case 401, 403:
		what = "the API key was rejected"
		if m.provider.keyEnv != "" {
			what += "; check " + m.provider.keyEnv + " or --api-key-file"
		}
	case 404:
		what = "the model or address was not found; check --model"
	case 429:
		what = "the rate limit or quota is used up; try again later"
	}
	return fmt.Errorf("%s: %s (HTTP %d: %s)", m, what, status, detail)
}
