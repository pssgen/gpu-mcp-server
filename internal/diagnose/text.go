package diagnose

import (
	"fmt"
	"io"
	"strings"
)

// WriteText prints the report for people. Gaps are sources that failed.
func (r Report) WriteText(w io.Writer, gpus int, gaps []string) {
	problems, notes := 0, 0
	for _, f := range r.Findings {
		if f.Severity == Info {
			notes++
		} else {
			problems++
		}
	}
	switch {
	case gpus == 0:
		fmt.Fprintln(w, "No GPU found.")
	case problems == 0:
		fmt.Fprintf(w, "No problem found on %s.\n", count(gpus, "GPU"))
	default:
		fmt.Fprintf(w, "%s on %s\n", count(problems, "problem"), count(gpus, "GPU"))
	}
	for _, f := range r.Findings {
		label := strings.ToUpper(string(f.Severity))
		if f.Severity == Info {
			label = "NOTE"
		}
		sure := ""
		if f.Confidence != "high" {
			sure = " (" + f.Confidence + " confidence)"
		}
		fmt.Fprintf(w, "\n%-9s %s%s\n          %s\n", label, f.Subject, sure, f.Summary)
		fmt.Fprintf(w, "  Seen:   %s\n  Fix:    %s\n", strings.Join(f.Evidence, ", "), f.Recommendation)
	}
	if missing := append(append([]string{}, r.NotEvaluated...), gaps...); len(missing) > 0 {
		fmt.Fprintln(w, "\nNot checked")
		for _, m := range missing {
			fmt.Fprintf(w, "  - %s\n", m)
		}
	}
}

func count(n int, what string) string {
	if n == 1 {
		return "1 " + what
	}
	return fmt.Sprintf("%d %ss", n, what)
}
