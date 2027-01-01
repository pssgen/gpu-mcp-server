package config

import (
	"io"
	"testing"
)

func TestParse(t *testing.T) {
	t.Setenv("PROMETHEUS_URL", "")
	t.Setenv("GPU_MCP_MODEL", "")
	for name, tc := range map[string]struct {
		args []string
		ok   bool
	}{
		"defaults":           {nil, true},
		"prometheus":         {[]string{"--prometheus-url", "http://prom:9090"}, true},
		"bad url":            {[]string{"--prometheus-url", "prom:9090"}, false},
		"promql without url": {[]string{"--enable-promql"}, false},
		"missing binary":     {[]string{"--nvidia-smi", "/does/not/exist"}, false},
		"stray argument":     {[]string{"hello"}, false},
		"agent flag":         {[]string{"--model", "x"}, false},
		"rules only":         {[]string{"diagnose"}, true},
		"question, no model": {[]string{"diagnose", "why?"}, false},
		"url without model":  {[]string{"diagnose", "--base-url", "http://x"}, false},
		"bad base url":       {[]string{"diagnose", "--model", "m", "--base-url", "x"}, false},
	} {
		if _, err := Parse(tc.args, io.Discard); (err == nil) != tc.ok {
			t.Errorf("%s: err = %v", name, err)
		}
	}
	t.Setenv("PROMETHEUS_URL", "http://prom:9090")
	t.Setenv("GPU_MCP_MODEL", "ollama/x")
	c, err := Parse([]string{"diagnose", "--nvidia-smi", "off", "why", "is it slow?"}, io.Discard)
	if err != nil || !c.Diagnose || c.Question != "why is it slow?" || c.NvidiaSMI != "" || c.PrometheusURL == "" || c.Model != "ollama/x" {
		t.Errorf("config = %+v, err = %v", c, err)
	}
}
