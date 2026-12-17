"""Measures LLM decoding speed and GPU power with Ollama, for the calibration of the
per-iteration overhead used by the simulator (config.OVERHEAD_S).

For every combination of model x SM-clock lock x concurrency it records the aggregate and
per-request generation speed, the prompt-processing speed, the average GPU power, the energy
per generated token and the SM clock. The single-stream decoding speed of Qwen2.5-3B
(calibration/decode_speed_qwen2.5-3b.csv, concurrency 1, no clock lock: 103.7 tokens/s) gives
9.64 ms per token; with 1.93 GB of weights and 336 GB/s of memory bandwidth (RTX 3060 Laptop)
the weight-streaming time is 5.74 ms, which leaves 3.9 ms of per-iteration overhead.

Requirements: a running Ollama server, nvidia-smi on the PATH, and administrator rights if the
clock or power limit is changed.
"""

import subprocess
import threading
import time
import statistics
from concurrent.futures import ThreadPoolExecutor

import requests
import pandas as pd

OLLAMA_URL = "http://localhost:11434"
MODELS = ["qwen2.5:3b"]
CONCURRENCY = [1, 2, 4, 8]
NUM_PREDICT = 256
REPEATS = 3

CHANGE_POWER_LIMIT = False
POWER_LIMITS_W = [80, 65, 50, 40]
CHANGE_CLOCK = True
CLOCK_LOCKS_MHZ = [None, 1500, 1350, 1200, 1050, 900]

GPU_INDEX = 0
SAMPLE_PERIOD_S = 0.1
IDLE_SECONDS = 10
COOLDOWN_S = 3
RESULT_CSV = "decode_speed_results.csv"
PROMPT = ("Write a long, detailed story about a lighthouse keeper who discovers an old map. "
          "Describe the places, the people and the journey in many paragraphs.")


def smi(args):
    r = subprocess.run(["nvidia-smi"] + args, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def query(fields):
    code, out = smi([f"--id={GPU_INDEX}", f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
    if code != 0:
        raise RuntimeError("nvidia-smi failed: " + out)
    return [x.strip() for x in out.splitlines()[0].split(",")]


def set_power_limit(w):
    code, out = smi([f"--id={GPU_INDEX}", "-pl", str(w)])
    if code != 0:
        print(f"  could not set power limit {w} W: {out}")
        return False
    return True


def lock_clock(mhz):
    if mhz is None:
        smi([f"--id={GPU_INDEX}", "-rgc"])
        return True
    code, out = smi([f"--id={GPU_INDEX}", "-lgc", f"{mhz},{mhz}"])
    if code != 0:
        print(f"  could not lock clock at {mhz} MHz: {out}")
        return False
    return True


class PowerSampler:
    """Samples GPU power, SM clock and utilization in a background thread."""

    def __init__(self):
        self.samples = []
        self._stop = threading.Event()

    def _run(self):
        while not self._stop.is_set():
            try:
                p, clk, util = query("power.draw,clocks.sm,utilization.gpu")
                self.samples.append((time.time(), float(p), float(clk), float(util)))
            except Exception:
                pass
            time.sleep(SAMPLE_PERIOD_S)

    def __enter__(self):
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.t.join()

    def stats(self):
        if len(self.samples) < 2:
            return float("nan"), float("nan"), float("nan"), float("nan")
        ts = [s[0] for s in self.samples]; ps = [s[1] for s in self.samples]
        energy = sum((ts[i + 1] - ts[i]) * (ps[i] + ps[i + 1]) / 2 for i in range(len(ts) - 1))
        return (statistics.mean(ps), energy,
                statistics.mean(s[2] for s in self.samples), statistics.mean(s[3] for s in self.samples))


def generate(model):
    r = requests.post(f"{OLLAMA_URL}/api/generate", timeout=600, json={
        "model": model, "prompt": PROMPT, "stream": False, "keep_alive": "30m",
        "options": {"num_predict": NUM_PREDICT, "temperature": 0.0, "seed": 1}})
    r.raise_for_status()
    j = r.json()
    return {"gen_tokens": j.get("eval_count", 0), "gen_s": j.get("eval_duration", 0) / 1e9,
            "prompt_tokens": j.get("prompt_eval_count", 0), "prompt_s": j.get("prompt_eval_duration", 0) / 1e9}


def run_setting(model, conc):
    with PowerSampler() as ps:
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=conc) as ex:
            res = list(ex.map(lambda _: generate(model), range(conc)))
        wall = time.time() - t0
    p_avg, energy, clk, util = ps.stats()
    tokens = sum(r["gen_tokens"] for r in res)
    per_req = statistics.mean(r["gen_tokens"] / r["gen_s"] for r in res if r["gen_s"] > 0)
    prefill = statistics.mean(r["prompt_tokens"] / r["prompt_s"] for r in res if r["prompt_s"] > 0) \
        if any(r["prompt_s"] > 0 for r in res) else float("nan")
    return {"tokens_total": tokens, "wall_s": wall, "throughput_tok_s": tokens / wall,
            "per_request_tok_s": per_req, "prefill_tok_s": prefill, "avg_power_W": p_avg,
            "energy_J": energy, "J_per_token": energy / tokens if tokens else float("nan"),
            "sm_clock_MHz": clk, "gpu_util_%": util}


def main():
    name, default_pl, min_pl, max_pl = query("name,power.default_limit,power.min_limit,power.max_limit")
    print(f"GPU: {name} | default power limit {default_pl} W (allowed {min_pl}-{max_pl} W)")
    requests.get(f"{OLLAMA_URL}/api/tags", timeout=10).raise_for_status()

    with PowerSampler() as ps:
        time.sleep(IDLE_SECONDS)
    idle_w = ps.stats()[0]
    print(f"Idle power: {idle_w:.1f} W")

    pls = POWER_LIMITS_W if CHANGE_POWER_LIMIT else [None]
    clks = CLOCK_LOCKS_MHZ if CHANGE_CLOCK else [None]
    rows = []
    try:
        for model in MODELS:
            print(f"\n=== {model}: warm-up ===")
            generate(model)
            for pl in pls:
                if pl is not None and not set_power_limit(pl):
                    continue
                for clk in clks:
                    if CHANGE_CLOCK and not lock_clock(clk):
                        continue
                    for conc in CONCURRENCY:
                        reps = []
                        for _ in range(REPEATS):
                            reps.append(run_setting(model, conc))
                            time.sleep(COOLDOWN_S)
                        avg = {k: statistics.mean(r[k] for r in reps) for k in reps[0]}
                        row = {"model": model, "power_limit_W": pl if pl else float(default_pl),
                               "clock_lock_MHz": clk if clk else 0, "concurrency": conc,
                               "idle_power_W": idle_w, **avg}
                        rows.append(row)
                        print(f"PL={row['power_limit_W']:>5.0f}W clk={row['clock_lock_MHz']:>4} conc={conc}: "
                              f"{avg['throughput_tok_s']:7.1f} tok/s, {avg['avg_power_W']:6.1f} W, "
                              f"{avg['J_per_token']:.3f} J/tok, SM {avg['sm_clock_MHz']:.0f} MHz")
                        pd.DataFrame(rows).to_csv(RESULT_CSV, index=False)
    finally:
        if CHANGE_CLOCK:
            lock_clock(None)
        if CHANGE_POWER_LIMIT:
            set_power_limit(int(float(default_pl)))
        print("\nGPU settings restored to default.")

    df = pd.DataFrame(rows)
    df.to_csv(RESULT_CSV, index=False)
    print(f"\nSaved to {RESULT_CSV}")
    return df


if __name__ == "__main__":
    main()
