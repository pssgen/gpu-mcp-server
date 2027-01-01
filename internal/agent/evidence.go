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
			for _, n := range number.FindAllString(v, -1) {
				if f, err := strconv.ParseFloat(n, 64); err == nil {
					e.addNumber(f)
				}
			}
		}
	case float64:
		e.addNumber(v)
	}
}

// addNumber also accepts the rounded value. Small numbers prove nothing.
func (e *evidence) addNumber(v float64) {
	if v >= 10 {
		e.numbers[strconv.FormatFloat(v, 'f', -1, 64)] = true
		e.numbers[strconv.FormatFloat(math.Round(v), 'f', -1, 64)] = true
	}
}

var number = regexp.MustCompile(`\d+(?:\.\d+)?`)

// supports reports whether the text names something the tools reported or
// quotes a value they measured. It does not prove that the text is right.
func (e *evidence) supports(text string) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	lower := strings.ToLower(text)
	for n := range e.names {
		if strings.Contains(lower, n) {
			return true
		}
	}
	return slices.ContainsFunc(number.FindAllString(strings.ReplaceAll(text, ",", ""), -1), func(n string) bool { return e.numbers[n] })
}
