# gpu-mcp-server

Find out what slows down your NVIDIA GPUs, from the command line or from any AI agent that speaks [MCP](https://modelcontextprotocol.io). It is one Go binary, it only reads, and it works with the AI provider of your choice or with none.

```console
$ gpu-mcp-server diagnose
7 problems on 8 GPUs

WARNING   container training/vision-train-0/main
          The GPU waits for the CPU: the container is out of CPU while its GPU is underused.
  Seen:   CPU limit 4 cores, CPU throttled in 62% of periods, GPU 1 on node-a utilization 22%
  Fix:    Raise or remove the container's CPU limit. Then move preprocessing or tokenization to more workers, or to the GPU.
...
```

## Quick start

With Go 1.27 or later:

```sh
go install github.com/pssgen/gpu-mcp-server@latest
export PROMETHEUS_URL=http://your-prometheus:9090   # optional on a GPU host
gpu-mcp-server diagnose
```

On a GPU host, `nvidia-smi` is found automatically. Prometheus adds other nodes, containers, model servers and history.

**No GPU?** Start a simulated fleet with seven problems to find (needs Docker), from a clone of this repository:

```sh
docker compose -f demo/compose.yaml up -d --build
PROMETHEUS_URL=http://localhost:9090 go run . diagnose   # after about 15 seconds
```

## Ask an AI to investigate

Choose a model as `provider/model` and ask a question:

```sh
export OPENAI_API_KEY=...
gpu-mcp-server diagnose --model openai/MODEL "Why is time to first token so high?"
```

| Provider | API key |
| --- | --- |
| `openai` | `OPENAI_API_KEY` |
| `anthropic` | `ANTHROPIC_API_KEY` |
| `google` | `GEMINI_API_KEY` |
| `mistral` | `MISTRAL_API_KEY` |
| `groq` | `GROQ_API_KEY` |
| `deepseek` | `DEEPSEEK_API_KEY` |
| `xai` | `XAI_API_KEY` |
| `openrouter` | `OPENROUTER_API_KEY` |
| `ollama` | none; runs on your machine |
| any other OpenAI-compatible service | `AI_API_KEY`, with `--base-url https://host/v1 --model MODEL` |

- Leave out the model name, as in `--model ollama`, to list what is available (not for `anthropic`).
- Set `GPU_MCP_MODEL` to make a model your default, or `--api-key-file` to read the key from a file.
- Choose a model that supports tool calling. It starts from the plain `diagnose` findings and looks deeper. An answer that cites nothing from your telemetry is discarded.
- For Ollama, raise the context length, for example with `OLLAMA_CONTEXT_LENGTH=32768`. Small models can misread the data, so compare their claims with the plain report.

**Privacy:** the provider receives the telemetry the model reads, including node, pod, process and model names. With `ollama`, it stays on your machine.

## Connect your own agent

Add the server to any MCP client:

```json
{
  "mcpServers": {
    "gpu": {
      "command": "gpu-mcp-server",
      "env": { "PROMETHEUS_URL": "http://your-prometheus:9090" }
    }
  }
}
```

For a remote GPU host, use `"command": "ssh"` with `"args": ["gpu-host", "gpu-mcp-server"]`.

| Tool | What it does |
| --- | --- |
| `diagnose_gpu_bottleneck` | Ranked problems with evidence and a fix |
| `get_gpu_status` | Utilization, memory, temperature, power, clocks, PCIe, errors |
| `list_gpu_processes` | Processes on this host's GPUs |
| `get_container_usage` | CPU, throttling, memory and OOM kills of GPU containers |
| `get_model_serving_metrics` | Queue, KV cache, throughput and latency of vLLM and SGLang |
| `get_metric_history` | One metric over time, with its trend |
| `check_telemetry` | Which sources work and which metrics exist |

`--enable-promql` adds `query_prometheus`, which can read every metric in Prometheus. The `investigate_gpus` prompt holds the investigation steps.

## What it finds

- **Hardware:** XID, ECC and row remap errors, overheating, power limits, slow or saturated PCIe links
- **Waste:** reserved but idle GPUs, GPUs in use less than half of the time, busy GPUs that do little math, uneven load within a pod
- **Host:** GPUs starved by a CPU limit, memory pressure, OOM kills
- **Serving:** full KV cache, saturated compute, queues while the GPU has room

A problem is marked with low or medium confidence where the metrics cannot tell two causes apart, such as a full GPU and a low concurrency limit.

Missing metrics are never shown as zero, and every report lists what it could not check.

## What Prometheus should scrape

| For | Scrape |
| --- | --- |
| GPUs | [DCGM exporter](https://github.com/NVIDIA/dcgm-exporter), old or new metric names, with Kubernetes labels on to link pods |
| Containers | cAdvisor, from the kubelet or standalone |
| Model servers | `/metrics` of vLLM, or of SGLang with `--enable-metrics` |

Throttle times, the power limit and the PCIe link speed are off by default in the DCGM exporter; enable them for better results. Without them, PCIe links are only checked on the host where the server runs, with `nvidia-smi`. If Prometheus needs a token, use `--prometheus-token-file`.

## Limits

- Tested with a simulated fleet and real `nvidia-smi` reports, not yet on a live GPU cluster.
- The exporter keeps the last XID error forever. An error that did not appear within the window is reported with low confidence, because it may be old.
- Thresholds are fixed in `internal/diagnose`; they are starting points, not tuned to your workloads.
- Workload names could try to instruct an AI agent. Agents are told to treat them as data, which lowers the risk but does not remove it.
- NVIDIA only. No HTTP transport and no per-process utilization.

## Development

```sh
go vet ./... && go test ./...
go test -tags e2e -count=1 ./test/e2e   # needs the simulated fleet
```

## License

[Apache 2.0](LICENSE). The sample reports in `internal/telemetry/testdata` come from Telegraf and keep their [MIT license](internal/telemetry/testdata/README.md).
