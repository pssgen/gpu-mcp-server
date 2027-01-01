package agent

import (
	"encoding/json"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

// evidence remembers what the tools returned, to tell a report on this
// infrastructure from generic advice.
type evidence struct {
	mu      sync.Mutex
	names   map[string]bool
	numbers map[string]bool
}

// nameKeys hold identifiers that do not occur in general advice. Namespaces
// and container names are left out: they are often plain words.
var nameKeys = []string{"node", "pod", "uuid", "model", "workload", "Hostname", "UUID", "model_name"}

func (e *evidence) add(r *mcp.CallToolResult) {
	if r.IsError {
		return
	}
	b, err := json.Marshal(r.StructuredContent)
	if err != nil {
		return
	}
	var v any
	if json.Unmarshal(b, &v) != nil {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.names == nil {
		e.names, e.numbers = map[string]bool{}, map[string]bool{}
	}
	e.walk("", v)
}

func (e *evidence) walk(key string, v any) {
	switch v := v.(type) {
	case map[string]any:
		for k, x := range v {
			e.walk(k, x)
		}
	case []any:
		for _, x := range v {
			e.walk(key, x)
		}
	case string:
		if slices.Contains(nameKeys, key) && len(v) >= 5 {
			e.names[strings.ToLower(v)] = true
		}
		// Findings carry their measurements as text.
		if key == "evidence" {
			for _, f := range values(v) {
				e.addNumber(f)
			}
		}
	case float64:
		e.addNumber(v)
	}
}

// addNumber also accepts the rounded value. Small numbers and 100 are too
// common to prove anything.
func (e *evidence) addNumber(v float64) {
	for _, x := range []float64{v, math.Round(v)} {
		if x >= 10 && x != 100 {
			e.numbers[strconv.FormatFloat(x, 'f', -1, 64)] = true
		}
	}
}

// number skips digits that belong to a name, such as A100 or node-12.
var number = regexp.MustCompile(`(?:^|[^\w.-])(\d+(?:\.\d+)?)`)

func values(text string) []float64 {
	var out []float64
	for _, m := range number.FindAllStringSubmatch(strings.ReplaceAll(text, ",", ""), -1) {
		if f, err := strconv.ParseFloat(m[1], 64); err == nil {
			out = append(out, f)
		}
	}
	return out
}

// supports reports whether the text names something the tools reported or
// quotes at least two values they measured. What the question already said
// does not count. It does not prove that the text is right.
func (e *evidence) supports(text, question string) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	text, question = strings.ToLower(text), strings.ToLower(question)
	for n := range e.names {
		if strings.Contains(text, n) && !strings.Contains(question, n) {
			return true
		}
	}
	asked := values(question)
	quoted := map[float64]bool{}
	for _, f := range values(text) {
		if e.numbers[strconv.FormatFloat(f, 'f', -1, 64)] && !slices.Contains(asked, f) {
			quoted[f] = true
		}
	}
	return len(quoted) >= 2
}
