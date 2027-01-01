# gpu-mcp-server

An [MCP](https://modelcontextprotocol.io) server that lets AI agents inspect GPU infrastructure and find out what slows it down. It is one Go binary that only reads, and it includes an agent that runs the investigation for you.

- **One view of each GPU.** `nvidia-smi` on the host and the DCGM exporter in Prometheus are merged by GPU UUID, and linked to the containers, processes and model servers that use the GPU.
- **Bottlenecks, not just metrics.** `diagnose_gpu_bottleneck` applies fixed rules and returns ranked findings with evidence and a fix. The same data always gives the same findings.
- **Missing is not healthy.** A metric that is not reported is left out, never shown as zero, and checks that lacked data are listed.

## Tools

| Tool | What it does |
| --- | --- |
| `diagnose_gpu_bottleneck` | Ranked findings across GPUs, containers and model servers |
| `get_gpu_status` | Utilization, memory, temperature, power, clocks, PCIe, errors, containers |
| `list_gpu_processes` | Processes on this host's GPUs, with memory and container |
| `get_container_usage` | CPU, CPU throttling, memory, OOM kills and disk reads |
| `get_model_serving_metrics` | Queue, KV cache, preemptions, throughput and latency of vLLM and SGLang |
| `get_metric_history` | One metric over time, with its trend |
| `check_telemetry` | Which sources work and which metrics exist |
| `query_prometheus` | Any instant PromQL query; only with `--enable-promql` |

The `investigate_gpus` prompt gives any MCP client the built-in agent's investigation steps.

The diagnosis recognizes:

- **Hardware:** XID, ECC and row remap errors, thermal throttling, power limits, degraded or saturated PCIe links
- **Efficiency:** idle GPUs that hold memory, busy GPUs that do little math, memory bandwidth limits, uneven load between a pod's GPUs
- **Host:** GPUs starved by a CPU limit, host memory pressure, OOM kills
- **Serving:** exhausted KV cache, saturated compute, queues while the GPU has room

## Try it without a GPU

The demo simulates six GPUs on two nodes, with five problems to find. It needs Docker and Go 1.27 or later.

```sh
docker compose -f demo/compose.yaml up -d --build
go build -o bin/ . ./demo/gpusim
claude mcp add gpu-demo -- "$PWD/bin/gpu-mcp-server" --prometheus-url http://localhost:9090 --nvidia-smi "$PWD/bin/gpusim"
```

Wait about 15 seconds for the first metrics, then ask: "What is wrong with my GPUs?" If port 9090 is taken, set `PROMETHEUS_PORT`. On Windows the binaries end in `.exe`.

## Use it on real GPUs

```sh
claude mcp add gpu -- /path/to/gpu-mcp-server --prometheus-url http://prometheus:9090
```

`nvidia-smi` is used if it is in `PATH`. To reach another GPU host, run the server there over SSH:

```sh
claude mcp add gpu -- ssh gpu-host gpu-mcp-server --prometheus-url http://prometheus:9090
```

| What you want | What Prometheus must scrape |
| --- | --- |
| GPUs on all nodes, history | [DCGM exporter](https://github.com/NVIDIA/dcgm-exporter), with the metric names from before or after the renames in 4.9 and 4.10 |
| Which pod uses which GPU | DCGM exporter with Kubernetes labels enabled |
| Container resources | cAdvisor, from the kubelet or standalone |
| Model serving | `/metrics` of vLLM, or of SGLang with `--enable-metrics` |

With `nvidia-smi` alone you still get status, processes and the hardware checks. Processes are only visible on the host the server runs on. Some checks use DCGM fields that are off by default, such as the throttle times and the power limit; `check_telemetry` shows what is missing.

### Options

| Flag | Default | Meaning |
| --- | --- | --- |
| `--prometheus-url` | none | Prometheus or a compatible API |
| `--prometheus-token-file` | none | Bearer token, read again for each request |
| `--nvidia-smi` | `auto` | Path to the binary, or `off` |
| `--procfs` | `/proc` | The host's procfs, used to find a process's container |
| `--enable-promql` | off | Add `query_prometheus` |
| `--request-timeout` | `30s` | Time limit for one tool call |
| `--version` | | Print the version |

## The diagnosis agent

```sh
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
gpu-mcp-server diagnose --prometheus-url http://prometheus:9090 "Why is time to first token so high?"
```

Claude starts from the rule-based findings, confirms them with the other tools, and prints a report with evidence and fixes. Tool calls appear on stderr, so the report can be redirected to a file. Without a question it does a general health check.

It uses the same MCP tools as any other client and cannot change anything. An answer given without reading telemetry is rejected. `--model` (default `claude-opus-5-6`), `--effort` and `--max-turns` control cost and depth.

**Tool results are sent to the Claude API.** They include node, pod, process and model names. Claude Opus 5.6 needs 30-day data retention; with zero data retention, choose another model. If a safety classifier declines a request, the API may answer with a fallback model.

## Limits

- Tested against a simulator and real `nvidia-smi` reports from several GPU models, not yet on a live GPU cluster.
- The rules' thresholds are fixed in `internal/diagnose`. They are sensible starting points, not tuned to your workloads.
- DCGM reports the last XID code without its time, so the finding asks you to check the kernel log.
- `--enable-promql` exposes every metric in Prometheus, not only GPU metrics.
- Process, container and model names come from workloads and could try to instruct an agent. The server tells agents to treat them as data, which lowers the risk but does not remove it.
- There is no HTTP transport, AMD or Intel GPU support, or per-process utilization.

## Development

```sh
go vet ./... && go test ./...
go test -tags e2e -count=1 ./test/e2e   # needs the demo stack; GPU_MCP_E2E_PROMETHEUS overrides the URL
```

Code layout: `internal/telemetry` (sources and metric names), `internal/diagnose` (pure rules), `internal/server` (MCP tools), `internal/agent` (the Claude agent), `demo` (simulated fleet).

The server also builds as a container with `docker build -t gpu-mcp-server .`. To see the host's GPUs and processes from a container, run it with `--gpus all --pid=host`.
