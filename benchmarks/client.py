from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
import httpx
import asyncio
import json
import random
import numpy as np
import argparse
from time import perf_counter


BASE_PROMPT = """You are a helpful assistant for a company that sells home internet service. Read the customer support conversation below and answer the question at the end.

Conversation:
Customer: Hi, my internet has been dropping out every evening for about a week now. It usually starts around seven o'clock and lasts until almost midnight. During that time the connection keeps disconnecting and reconnecting, and video calls are impossible.
Agent: I'm sorry to hear that. Let me check your line. Can you tell me which router model you are using and whether it is connected by cable or by Wi-Fi?
Customer: It's the gray router you sent me last year, and my laptop is on Wi-Fi. My partner's phone and the smart TV also lose the connection at the same time, so it doesn't seem to be just my laptop.
Agent: Thank you. I can see some packet loss on your line in the evenings, and the signal strength at your modem is lower than it should be. This is often caused by a loose or damaged coaxial cable, or by congestion in the neighborhood during peak hours. Have you moved any furniture or changed any cables recently?
Customer: Actually yes, we rearranged the living room two weeks ago and the cable from the wall now runs behind the sofa. It is bent quite sharply near the connector.
Agent: That could be the cause. A sharp bend can damage the cable and weaken the signal. We can send you a replacement cable for free, with standard delivery in three to five business days. In the meantime, please unplug the modem for thirty seconds and plug it back in. If the problem continues after you replace the cable, we will schedule a technician visit at no charge.

Customer: Okay, how long will the new cable take to arrive? I work from home and I really need this fixed quickly, because I have client meetings every evening this week.
Agent: Standard delivery takes three to five business days. I can upgrade you to express delivery, which usually arrives in one to two business days. I will also note on your account that you work from home, so that a technician visit is prioritized if it turns out to be needed.
Customer: Express delivery please. And can I get a credit for the days I couldn't work?
Agent: I have added a credit equal to seven days of service to your next bill, and I have requested express delivery for the cable. You will receive a confirmation email shortly.

Question: Summarize the customer's problem, the likely cause, and every action the agent promised, as a short bulleted list for the support team's internal notes.
"""



@dataclass
class RequestRecord:
    t_send: float
    t_end: float = 0.0
    t_tokens: list[float] = field(default_factory=list)
    completion_tokens: int = 0
    error: str | None = None
    prompt_tokens: int = 0

    @property
    def ttft(self) -> float | None:
        return self.t_tokens[0] - self.t_send if self.t_tokens else None

    @property
    def tpot(self) -> float | None:
        return (self.t_tokens[-1] - self.t_tokens[0]) / (self.completion_tokens - 1) if self.completion_tokens > 1 else None

    @property
    def e2e(self) -> float:
        return self.t_end - self.t_send

    @property
    def itls(self) -> list[float]:
        return [self.t_tokens[i+1] - self.t_tokens[i] for i in range(len(self.t_tokens) - 1)] if len(self.t_tokens) > 1 else []


async def stream_request(client: httpx.AsyncClient, url: str, prompt: str, max_tokens: int, t_scheduled: float | None = None) -> RequestRecord:
    t_tokens = []
    t_send = t_scheduled if t_scheduled is not None else perf_counter()
    completion_tokens = 0
    prompt_tokens = 0
    payload = {"prompt": prompt, "max_tokens": max_tokens, "stream": True, "stream_options":{"include_usage": True}, "ignore_eos": True}
    error = None
    try:
        async with client.stream("POST", url, json=payload) as response_stream:
            if response_stream.status_code != 200:
                body = await response_stream.aread()
                error = f"HTTP {response_stream.status_code}: {body[:200].decode(errors='replace')}"
            else:
                async for line in response_stream.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[len("data: "):]
                    if data == "[DONE]":
                        break
                    event = json.loads(data)
                    if event and event["choices"] and "text" in event["choices"][0]:
                        t_tokens.append(perf_counter())
                    if "usage" in event:
                        completion_tokens = event["usage"].get("completion_tokens", 0)
                        prompt_tokens = event["usage"].get("prompt_tokens", 0)
    except (httpx.HTTPError, json.JSONDecodeError) as e:
        error = f"{type(e).__name__}: {e}"
    if error is None and not t_tokens:
        error = "No tokens received"
    t_end = perf_counter()

    return RequestRecord(t_send=t_send, t_end=t_end, t_tokens=t_tokens, completion_tokens=completion_tokens, prompt_tokens=prompt_tokens, error=error)


async def run_open_loop(prompts: list[str], req_rate: float, max_tokens: int, url: str = "http://localhost:8000/v1/completions", seed: int = 0) -> list[RequestRecord]:
    rng = random.Random(seed)
    tasks = []
    limits = httpx.Limits(max_connections=None)
    async with httpx.AsyncClient(limits=limits, timeout=None) as client:
        t_next = perf_counter()
        for prompt in prompts:
            delay = t_next - perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(stream_request(client, url, prompt, max_tokens, t_scheduled=t_next)))
            t_next += rng.expovariate(req_rate)
        records = await asyncio.gather(*tasks)
    return list(records)


def summarise_records(records: list[RequestRecord], slo_ttft: float = 1.0, slo_tpot: float = 0.1) -> tuple[dict[str, dict[str, float]], dict[str, float], dict[str, float]]:
    ok = [r for r in records if r.error is None]
    error_rate = 1 - len(ok) / len(records) if len(records) > 0 else 0.0
    metric = {
        "ttft": [r.ttft for r in ok if r.ttft is not None], 
        "tpot": [r.tpot for r in ok if r.tpot is not None],
        "e2e": [r.e2e for r in ok],
        "itls": [itls for r in ok for itls in r.itls]
    }

    if len(records) > 1:
        arrival_span = max(r.t_send for r in records) - min(r.t_send for r in records)
        realized_rate = (len(records) - 1) / arrival_span if arrival_span > 0 else 0.0
    else:
        realized_rate = 0.0

    wall = max(r.t_end for r in records) - min(r.t_send for r in records) if records else 0.0
    requests_per_second = len(ok) / wall if wall > 0 else 0.0
    output_tokens_per_second = sum(r.completion_tokens for r in ok) / wall if wall > 0 else 0.0
    results = {}
    throughput = {}
    throughput["requests_per_second"] = requests_per_second
    throughput["output_tokens_per_second"] = output_tokens_per_second
    throughput["error_rate"] = error_rate
    throughput["realized_offered_rate"] = realized_rate
    throughput["mean_prompt_tokens"] = (sum(r.prompt_tokens for r in ok) / len(ok) if ok else 0.0)

    good = [r for r in ok if r.ttft is not None and r.ttft <= slo_ttft and r.tpot is not None and r.tpot <= slo_tpot]

    goodput = {
        "requests_per_second": len(good) / wall if wall > 0 else 0.0,
        "slo_attainment": len(good) / len(records) if len(records) > 0 else 0.0
    }


    for metric_name, values in metric.items():
        if values:
            p50, p95, p99 = np.percentile(values, [50, 95, 99])
            results[metric_name] = {"p50": p50, "p95": p95, "p99": p99}
    return results, throughput, goodput


def save_results(name: str, config: dict, latency: dict, throughput: dict, goodput: dict,
                 records: list[RequestRecord]) -> Path:
    """Write a summary to results/<name>.json and every per-request record to results/raw/<name>.json."""
    out_dir = Path("results")
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)

    summary = {
        "config": {**config, "timestamp": datetime.now().isoformat(timespec="seconds")},
        "latency": latency,
        "throughput": throughput,
        "goodput": goodput,
    }
    summary_path = out_dir / f"{name}.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=float))
    (out_dir / "raw" / f"{name}.json").write_text(json.dumps([asdict(r) for r in records]))
    return summary_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Open-loop load test against an OpenAI-style server")
    p.add_argument("--run-name", required=True, help="prefix for result files, e.g. baseline_fp16_l4")
    p.add_argument("--rates", type=float, nargs="+", default=[1, 2, 4, 6, 8, 12],
                   help="request rates (req/s) to sweep")
    p.add_argument("--n-requests", type=int, default=200, help="requests per rate")
    p.add_argument("--url", default="http://localhost:8000/v1/completions")
    return p.parse_args()


async def main():
    args = parse_args()
    run_name = args.run_name
    req_rates = args.rates
    config = {
        "url": args.url,
        "n_requests": args.n_requests,
        "max_tokens": 128,
        "seed": 0,
        "slo_ttft": 1.0,
        "slo_tpot": 0.1,
        "run_name": run_name,
    }
    for req_rate in req_rates:
        prompts = [f"[Rate {req_rate} Ticket #{i}] " + BASE_PROMPT for i in range(config["n_requests"])]
        print(f"Running benchmark with request rate {req_rate} requests/sec")
        records = await run_open_loop(prompts, req_rate=req_rate, max_tokens=config["max_tokens"],
                                      url=config["url"], seed=config["seed"])
        summary, throughput, goodput = summarise_records(records, config["slo_ttft"], config["slo_tpot"])
        save_results(f"{run_name}_rate{req_rate}", {**config, "nominal_rate": req_rate},
                     summary, throughput, goodput, records)
        for metric_name, values in summary.items():
            print(f"{metric_name:>5}: p50={values['p50'] * 1000:7.1f} ms  p95={values['p95'] * 1000:7.1f} ms  p99={values['p99'] * 1000:7.1f} ms")
        print(f"Error rate: {throughput['error_rate']:.2%}")
        print(f"Mean prompt tokens: {throughput['mean_prompt_tokens']:.0f}")
        print(f"nominal {req_rate} / realized {throughput['realized_offered_rate']:.2f} -> achieved {throughput['requests_per_second']:.2f} req/s")
        print(f"Output tokens per second: {throughput['output_tokens_per_second']:.2f}")
        print(f"Goodput: {goodput['requests_per_second']:.2f} req/s, SLO attainment: {goodput['slo_attainment']:.2%}")
        

if __name__ == "__main__":
    asyncio.run(main())
