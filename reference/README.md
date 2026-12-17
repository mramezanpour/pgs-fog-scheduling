# PGS reference experiments

This directory contains the full-footprint admission simulator and the data for Tables 4–6 and 8 and Figs. 2–4 of *Pricing the Prefill: Training-Free Prediction-Guided Request Scheduling for Low-Latency LLM Inference on Heterogeneous Edge Servers* by Mohammadreza Ramezanpour and Reihaneh Khorsand.

PGS estimates the latency of a request and the delay its placement imposes on co-located requests. Its batch-aware prefill price and sequential virtual state updates account for committed work within a slot. Descending predicted-footprint order is a scheduling heuristic.

The reference simulator uses realized output lengths for admission and may expose projected server states at decision boundaries. These experiments describe the privileged-information setting and do not estimate online dispatch performance. The prediction-based dynamic-admission simulator and its online dispatch experiments are in [`../dynamic/`](../dynamic/README.md).

## Repository structure

| File | Content |
|---|---|
| `config.py` | Hardware, model, workload and evaluation settings |
| `simulator.py` | Slotted simulator of iteration-level LLM serving: FIFO KV admission, batched prefill with carry-over, continuous batching, prefill-decode interference, noisy output-length predictions |
| `policies.py` | Random, round robin (RR), least loaded (LL), SAS, JSQ-speed and PGS |
| `drl.py` | DRL-Q, the contextual-bandit baseline (value-based learned dispatcher) |
| `stats.py` | Confidence intervals, paired Wilcoxon tests and result paths |
| `run_main.py` | Tables 4 and 5, scenarios S1 to S4 |
| `run_s5.py` | Tables 4 and 5, scenario S5 (memory-constrained 8B-class model) |
| `run_prompt_sweep.py` | Figure 3, effect of the prompt length |
| `run_sensitivity.py` | Figure 4, sensitivity to prediction error, fleet size, hardware mix and load |
| `run_ablation.py` | Table 6, ablation of PGS |
| `run_overhead.py` | Table 8, scheduling time per slot and DRL-Q training time |
| `run_routing.py` | Figure 2 data: per-request latencies and routing per GPU type |
| `make_figures.py` | Figures 2, 3 and 4 from the CSV files in `results/` |
| `plotstyle.py` | Common figure style |
| `calibration/` | Ollama/nvidia-smi script used to calibrate the per-iteration overhead, and its measurements |
| `results/` | CSV files and figures reported in the paper |

## Requirements

Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
```

PyTorch is needed only for DRL-Q and runs on the CPU. `requests` is needed only for the calibration script.

## Reproducing the results

Run each script from the `reference/` directory, for example `python run_main.py`. Every script writes its results to `results/`. Figure 2 is archived as an image with its reported aggregate data. The separate `../recheck_fig2/` contains the independent replication with per-request latency samples. Use `make_figures.py` with matched routing samples and aggregates from the same run.

| Paper item | Script | Output | Approximate runtime on a laptop CPU |
|---|---|---|---|
| Tables 4 and 5 (S1 to S4) | `run_main.py` | `main_results.csv` | 1 h |
| Tables 4 and 5 (S5) | `run_s5.py` | `s5_results.csv` | 30 to 60 min |
| Figure 2 | `run_routing.py`, then `make_figures.py` | `routing_latencies.csv`, `routing_numbers.csv`, `fig2_routing.png` | 5 to 10 min |
| Figure 3 | `run_prompt_sweep.py`, then `make_figures.py` | `prompt_sweep.csv`, `fig3_prompt_sweep.png` | 1 to 2 h |
| Figure 4 | `run_sensitivity.py`, then `make_figures.py` | `sensitivity.csv`, `fig4_sensitivity.png` | 30 to 60 min |
| Table 6 | `run_ablation.py` | `ablation.csv`, `ablation_table6.csv` | 30 to 60 min |
| Table 8 | `run_overhead.py` | `overhead.csv` | 10 min |

Run `run_overhead.py` on an otherwise idle machine, because it measures wall-clock time.

All methods are evaluated on the same 10 paired seeds (5 in the sensitivity study). DRL-Q is trained for 120 episodes on seeds that are disjoint from the evaluation seeds. The heuristics and PGS are fully deterministic for a given seed. DRL-Q results can differ slightly across PyTorch versions and hardware.

## Simulation setting

| Parameter | Value |
|---|---|
| Edge servers | 3 × RTX 3080, 3 × RTX 3090, 2 × RTX 4090 |
| Memory bandwidth (GB/s) | 760 / 936 / 1008 |
| KV budget (GB) | 6 / 20 / 20 (S1 to S4), 2.8 / 16.8 / 16.8 (S5) |
| Prefill throughput (tokens/s) | 2500 / 4000 / 8000 |
| Model, S1 to S4 | Llama-3.2-1B, FP16, 2.47 GB of weights, 32 KB of KV cache per token |
| Model, S5 | 8B-class, INT4, 5.7 GB of weights, 128 KB of KV cache per token |
| Per-iteration overhead | Nominal 3.9 ms residual; RTX 3060 Laptop GPU calibration input (see `calibration/`) |
| Prefill-decode interference | decoding slowed by 30% while a prefill batch runs |
| Slot length and horizon | 1 s; 150 arrival slots, then up to 400 drain slots |
| Prompt and output lengths | log-normal, shape 0.9 |
| Output-length prediction | multiplicative log-normal error, σ = 0.3 |

The scenarios are S1 (40 requests/s, 70-token prompts), S2 (90 requests/s), S3 (bursty, nominal 60 requests/s), S4 (20 requests/s, 1500-token prompts) and S5 (8B-class model, 1500-token prompts, 300-token outputs, bursty, nominal 12 requests/s). The mean output length is 215 tokens in S1 to S4.

See the [main README](../README.md) for citation and licensing information.
