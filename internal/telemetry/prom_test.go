package telemetry

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// fakeProm answers a query with the samples whose key it contains.
func fakeProm(t *testing.T, samples map[string][]map[string]string) *Prom {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		result := []any{}
		// Each signal of a combined query is one label_replace call.
		for _, part := range strings.Split(r.FormValue("query"), "label_replace(") {
			for name, series := range samples {
				if !strings.Contains(part, name+"{") {
					continue
				}
				for _, s := range series {
					labels := map[string]string{}
					if _, tag, ok := strings.Cut(part, `"`+signalLabel+`", "`); ok {
						labels[signalLabel], _, _ = strings.Cut(tag, `"`)
					}
					for k, v := range s {
						if k != "value" {
							labels[k] = v
						}
					}
					result = append(result, map[string]any{"metric": labels, "value": []any{1, s["value"]}})
				}
			}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"status": "success", "data": map[string]any{"resultType": "vector", "result": result}})
	}))
	t.Cleanup(srv.Close)
	p, err := NewProm(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	return p
}

var fiveMinutes = Filter{Window: 5 * time.Minute}

func TestWorkloadLabels(t *testing.T) {
	c := &Collector{Prom: fakeProm(t, map[string][]map[string]string{"DCGM_FI_DEV_GPU_UTIL": {
		{"UUID": "a", "gpu": "10", "pod": "train-0", "namespace": "ml", "container": "main", "value": "40"},
		{"UUID": "a", "gpu": "10", "pod": "train-1", "namespace": "ml", "container": "main", "value": "90"},
		{"UUID": "b", "gpu": "2", "exported_pod": "chat-0", "exported_namespace": "llm", "pod": "nvidia-dcgm-exporter-x", "namespace": "gpu", "value": "1"},
		{"UUID": "c", "gpu": "3", "pod": "nvidia-dcgm-exporter-x", "namespace": "gpu", "value": "NaN"},
		{"UUID": "d", "gpu": "3", "pod": "nvidia-dcgm-exporter-x", "namespace": "gpu", "value": "0"},
	}})}
	gpus, _, err := c.GPUs(t.Context(), fiveMinutes)
	if err != nil {
		t.Fatal(err)
	}
	if len(gpus) != 3 || gpus[0].UUID != "b" || gpus[2].UUID != "a" {
		t.Fatalf("want b, d, a ordered by index, without the NaN sample: %+v", gpus)
	}
	if r := gpus[0].Containers; len(r) != 1 || r[0].String() != "llm/chat-0" {
		t.Errorf("relabeled workload = %v", r)
	}
	if len(gpus[1].Containers) != 0 {
		t.Errorf("the exporter is not a workload: %v", gpus[1].Containers)
	}
	if want(t, "shared GPU", gpus[2].UtilPct, 90); len(gpus[2].Containers) != 2 {
		t.Errorf("shared GPU containers = %v", gpus[2].Containers)
	}
	f := fiveMinutes
	f.Pod = "chat-0"
	if gpus, _, _ = c.GPUs(t.Context(), f); len(gpus) != 1 || gpus[0].UUID != "b" {
		t.Errorf("pod filter = %+v", gpus)
	}
}

func TestRemotePCIeLink(t *testing.T) {
	gpu := func(v string) []map[string]string {
		return []map[string]string{{"UUID": "a", "Hostname": "far", "value": v}}
	}
	c := &Collector{Prom: fakeProm(t, map[string][]map[string]string{"DCGM_FI_DEV_PCIE_LINK_GEN": gpu("4"), "DCGM_FI_DEV_PCIE_MAX_LINK_GEN": gpu("4"),
		"DCGM_FI_DEV_PCIE_LINK_WIDTH": gpu("8"), "DCGM_FI_DEV_PCIE_MAX_LINK_WIDTH": gpu("16")})}
	gpus, _, err := c.GPUs(t.Context(), fiveMinutes)
	if err != nil || len(gpus) != 1 {
		t.Fatalf("%v %v", gpus, err)
	}
	want(t, "gen", gpus[0].PCIeGen, 4)
	want(t, "width", gpus[0].PCIeWidth, 8)
	want(t, "max width", gpus[0].PCIeMaxWidth, 16)
}

func TestContainerLimits(t *testing.T) {
	main := func(v string) map[string]string {
		return map[string]string{"namespace": "ml", "pod": "p", "container": "main", "value": v}
	}
	c := &Collector{Prom: fakeProm(t, map[string][]map[string]string{
		"DCGM_FI_DEV_GPU_UTIL":               {{"UUID": "a", "namespace": "ml", "pod": "p", "container": "main", "value": "40"}},
		"container_spec_memory_limit_bytes":  {main("0")},
		"container_memory_working_set_bytes": {main("100"), {"namespace": "ml", "pod": "p", "value": "1"}, {"namespace": "ml", "pod": "other", "container": "main", "value": "1"}},
	})}
	got, _, err := c.Containers(t.Context(), fiveMinutes, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].MemoryLimitMiB != nil || got[0].MemoryLimitPct != nil || len(got[0].GPUs) != 1 {
		t.Errorf("want one container, without a memory limit, linked to its GPU: %+v", got)
	}
}

// Everything that fails must be visible, never an empty but healthy answer.
func TestUnreachablePrometheus(t *testing.T) {
	p, err := NewProm("http://127.0.0.1:1", "")
	if err != nil {
		t.Fatal(err)
	}
	c := &Collector{Prom: p}
	if _, err := c.Snapshot(t.Context(), fiveMinutes); err == nil {
		t.Error("want an error")
	}
	if src, _ := c.Check(t.Context(), time.Minute); src[1].OK {
		t.Error("prometheus reported as working")
	}
	if _, _, err := (&Collector{}).GPUs(t.Context(), fiveMinutes); err != ErrNoSource {
		t.Errorf("err = %v", err)
	}
}

func TestTokenIsReadPerRequest(t *testing.T) {
	var got []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = append(got, r.Header.Get("Authorization"))
		_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"vector","result":[]}}`))
	}))
	defer srv.Close()
	file := filepath.Join(t.TempDir(), "token")
	p, _ := NewProm(srv.URL, file)
	for _, token := range []string{"one\n", "two\n"} {
		if err := os.WriteFile(file, []byte(token), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := p.Query(t.Context(), "up"); err != nil {
			t.Fatal(err)
		}
	}
	if len(got) != 2 || got[0] != "Bearer one" || got[1] != "Bearer two" {
		t.Errorf("authorization = %q", got)
	}
}

func TestMatcherEscapes(t *testing.T) {
	if got := matcher("pod", `a"} or up{x="`); got != `pod="a\"} or up{x=\"",` {
		t.Errorf("got %s", got)
	}
}

func TestClockReasons(t *testing.T) {
	if got := strings.Join(clockReasons(0x44), ","); got != "sw_power_cap,hw_thermal_slowdown" {
		t.Errorf("got %s", got)
	}
	if clockReasons(0) == nil {
		t.Error("an empty mask must differ from missing data")
	}
}
