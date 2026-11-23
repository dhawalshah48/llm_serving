# Runbook: day-to-day commands

Where each command runs is marked: **[Mac]** = your laptop, **[VM]** = the GCP VM `llm-dev`.
Project `compression-aware-llm`, zone `us-central1-a`, VM `llm-dev` (spot L4, 200 GB boot disk).

---

## 1. Start a work session

### 1.1 Start the VM  [Mac]

```bash
gcloud compute instances start llm-dev --zone=us-central1-a
```

Powers the VM on. Billing for the GPU and CPUs starts now. Takes about a minute.

If it fails with `ZONE_RESOURCE_POOL_EXHAUSTED`, Google has no spot L4 free in this zone right now. Wait a few minutes and retry.

### 1.2 Connect  [Mac]

```bash
gcloud compute ssh llm-dev --zone=us-central1-a
```

Opens a terminal on the VM. If it says "connection refused", the VM is still booting: wait 30 s.

### 1.3 Start the model server inside tmux  [VM]

```bash
source ~/venv/bin/activate
```

Turns on the Python environment that has vLLM installed. Your prompt shows `(venv)` when it is active. Needed in every new terminal.

```bash
tmux new -s vllm
```

Opens a terminal session named `vllm` that keeps running after your SSH connection closes. Without it, a dropped connection kills the server.

```bash
vllm serve meta-llama/Llama-3.1-8B --dtype float16 --max-model-len 4096 \
  --gpu-memory-utilization 0.90 --port 8000 2>&1 | tee ~/vllm.log
```

Starts the server. What each flag does:

| Flag | Meaning |
|---|---|
| `meta-llama/Llama-3.1-8B` | Which model to load (downloaded once, then cached on disk) |
| `--dtype float16` | Keep weights in 16-bit. This is the baseline. |
| `--max-model-len 4096` | Longest prompt + output allowed. Smaller = more memory left for the KV cache. |
| `--gpu-memory-utilization 0.90` | vLLM may use 90% of GPU memory; the rest is headroom. |
| `--port 8000` | The server listens on port 8000. |
| `2>&1 \| tee ~/vllm.log` | Show output on screen AND save it to `~/vllm.log` (needed for the KV cache size line and for debugging). |

Wait for `Application startup complete` (about 2 minutes).

### 1.4 Leave the server running  [VM]

Press `Ctrl-b`, release, then press `d`. This detaches from tmux; the server keeps running.

| Want to... | Command |
|---|---|
| Go back to the server output | `tmux attach -t vllm` |
| List running tmux sessions | `tmux ls` |
| Stop the server | attach, then `Ctrl-c` |

---

## 2. Check the server works  [VM, a second terminal or after detaching]

```bash
curl -s localhost:8000/v1/models
```

Asks the server which model it serves. Any JSON back means it is alive.

```bash
curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"meta-llama/Llama-3.1-8B","prompt":"The capital of France is","max_tokens":10}'
```

Sends one real request. You should get a short text completion.

```bash
curl -s localhost:8000/metrics | grep -E "kv_cache|num_requests"
```

Prometheus metrics: running/waiting requests and KV cache usage. This is what monitoring will scrape later.

```bash
grep -E "KV cache|Maximum concurrency" ~/vllm.log | cut -c1-200
```

Prints the KV cache size in tokens (26,096 for the fp16 baseline on this L4).

---

## 3. Run a benchmark  [VM]

```bash
source ~/venv/bin/activate
cd ~/llm_serving
git pull
```

Activates the environment, goes to the repo, and fetches the code you pushed from your Mac. **Push from the Mac first** (`git add`, `git commit`, `git push`) or the VM will not have your latest edits.

```bash
pip install -q httpx numpy
```

One-time: the two libraries the client needs. Safe to repeat.

```bash
python -m benchmarks.client --run-name baseline_fp16_l4
```

Runs the full rate sweep (1, 2, 4, 6, 8, 12 req/s, 200 requests each) against the server on `localhost:8000`. For each rate it prints a latency table and writes `results/<run-name>_rate<R>.json` (summary) and `results/raw/<run-name>_rate<R>.json` (every request).

Options (all except `--run-name` are optional):

| Option | Meaning | Default |
|---|---|---|
| `--run-name NAME` | Prefix for the result files. **Required.** Use one name per experiment (for example `baseline_fp16_l4`, `int4_l4`). Reusing a name overwrites the earlier files. | none |
| `--rates 1 4 8` | Request rates to sweep, in requests per second | `1 2 4 6 8 12` |
| `--n-requests 200` | Requests sent at each rate | `200` |
| `--url URL` | Server endpoint | `http://localhost:8000/v1/completions` |

Examples:

```bash
# quick first pass to find where the server saturates
python -m benchmarks.client --run-name baseline_fp16_l4_quick --rates 1 4 8 --n-requests 100

# re-run one rate that was interrupted by a preemption
python -m benchmarks.client --run-name baseline_fp16_l4 --rates 6
```

A full sweep takes about 8 to 12 minutes. Run it inside tmux (`tmux new -s bench`) so a dropped connection does not kill it. Results are saved after each rate, so a preemption only loses the rate in progress.

Short runs underestimate throughput, because the wall clock includes the last request's tail. Use the default 200 requests for numbers you report.

### Copy results to your Mac  [Mac]

```bash
gcloud compute scp --recurse --zone=us-central1-a \
  llm-dev:~/llm_serving/results ./results-from-vm
```

Downloads the results folder from the VM. Do this **before stopping the VM** and certainly before any delete: a preempted VM keeps its disk, but copying is cheap insurance.

---

## 4. End a work session  [Mac]

```bash
gcloud compute instances stop llm-dev --zone=us-central1-a
```

**Always do this when you step away.** Closing the SSH window does NOT stop the VM or the billing.

While stopped: no GPU/CPU charge. The 200 GB disk still costs money (roughly $20 a month; check the pricing page). Everything on the disk (venv, model weights, repo) is kept. The server process is not: you start it again next time.

Check the state at any time:

```bash
gcloud compute instances describe llm-dev --zone=us-central1-a \
  --format="value(status,scheduling.provisioningModel)"
```

`RUNNING` / `TERMINATED` and `SPOT` / `STANDARD`.

---

## 5. If the connection suddenly drops (preemption)

Spot VMs can be reclaimed by Google at any time. The SSH window closes with "Connection closed by remote host".

1. Confirm it was a preemption  [Mac]:
   ```bash
   gcloud compute operations list --zones=us-central1-a \
     --filter="operationType=compute.instances.preempted" --limit=5
   ```
   A new entry with a time that matches your drop confirms it.
2. Start the VM again (section 1.1), reconnect (1.2), restart the server (1.3). The server and any running benchmark are gone; the disk is fine.
3. Re-run any benchmark that was interrupted. Partial results are not usable.

If it is preempted again within minutes, the zone is short on capacity. Options: wait and retry, or run on-demand (standard) for the measurement runs. A spot VM cannot be switched to standard in place; you delete the VM keeping its disk and create a new one:

```bash
gcloud compute instances delete llm-dev --zone=us-central1-a --keep-disks=boot
```

Removes only the VM. `--keep-disks=boot` is what keeps the disk. Never run delete without it.

```bash
gcloud compute instances create llm-dev \
  --zone=us-central1-a \
  --machine-type=g2-standard-8 \
  --accelerator=type=nvidia-l4,count=1 \
  --maintenance-policy=TERMINATE \
  --disk=name=llm-dev,boot=yes,auto-delete=no
```

Creates a standard VM on the same disk. For spot, add `--provisioning-model=SPOT --instance-termination-action=STOP`.

| Flag | Meaning |
|---|---|
| `--machine-type=g2-standard-8` | 8 vCPUs, 32 GB RAM, the machine family that carries L4 GPUs |
| `--accelerator=type=nvidia-l4,count=1` | Attach one L4 GPU |
| `--maintenance-policy=TERMINATE` | Required for GPU VMs (they cannot live-migrate) |
| `--disk=name=llm-dev,boot=yes,auto-delete=no` | Boot from the existing disk; keep it if the VM is deleted |
| `--instance-termination-action=STOP` | (spot) When reclaimed, stop the VM instead of deleting it |

---

## 6. Local mock server (Mac, no GPU)  [Mac]

```bash
python benchmarks/mock_server.py --ttft-ms 300 --tpot-ms 61 --max-concurrency 32
```

A fake OpenAI-style server for testing the client. `--ttft-ms` and `--tpot-ms` set its fake latencies, `--max-concurrency` how many requests it serves at once (the rest queue). The mock ignores `ignore_eos` and does not model prefix caching, so it cannot test those.

```bash
python -m benchmarks.client --run-name mock_test --rates 1 4 --n-requests 20
```

Run it in a second terminal. This is a quick local check: two rates, 20 requests each. Always use a `mock_...` run name locally so mock numbers never share a file name with real results (`results/mock*` is in `.gitignore`). Nothing needs editing in the code between local and GPU runs.

If the port is taken by an old mock: `lsof -i :8000`, then `kill <PID>`.

---

## 7. Common problems

| Symptom | Likely cause | Fix |
|---|---|---|
| `ensurepip is not available` when making a venv | Missing package | `sudo apt install -y python3.10-venv` |
| vLLM crashes with a gcc error about `cuda_utils.c` | Missing C headers | `sudo apt install -y python3.10-dev build-essential` |
| `401` / `gated repo` on model download | Not logged in to Hugging Face | `hf auth login` with a read token that has Llama access |
| `CUDA out of memory` at startup | Not enough memory left for the KV cache | Lower `--max-model-len` (for example 2048) |
| `Permission denied` for a path starting with `/Users` on the VM | Mac path used on the VM | The VM home is `/home/dhawal`; use `~/...` |
| Smoke-test numbers look too good | Prefix caching on identical prompts | Start each prompt with a unique marker (`[Ticket #i]`) |

## 8. Money rules

- Stop the VM when you are not actively using it (section 4).
- A running on-demand GPU is the expensive mistake; spot is cheaper but can be reclaimed.
- A budget alert does not stop spending. It only emails you.
- Never put the Hugging Face token or the contents of `.env` in a chat, commit or screenshot.
