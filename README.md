# Prediction-Guided Scheduling (PGS)

Simulation framework and experiment data for:

**Pricing the Prefill: Training-Free Prediction-Guided Request Scheduling for Low-Latency LLM Inference on Heterogeneous Edge Servers**

Mohammadreza Ramezanpour and Reihaneh Khorsand

PGS dispatches requests across heterogeneous GPU servers using estimated request latency and the latency imposed on co-located requests. Its virtual state is updated after each assignment to account for queued prefill work, decoding interference and KV-cache demand.

## Requirements

Python 3.10 or later. The dynamic-admission experiments run on CPUs.

```bash
python -m pip install -r requirements.txt
```

PyTorch is required for the DRL-Q reference baseline, and Matplotlib for figure generation. GPU measurements are optional. For the dynamic-admission experiments and offline verification alone, install `dynamic/requirements.txt` instead.

## Usage

Verify the supplied experiment data and run the temporal regression test (offline; regenerates `dynamic/paired_stats.csv` and `dynamic/gate_summary.csv`):

```bash
python verify_results.py
```

Run the dynamic-admission experiments:

```bash
python run_experiments.py
```

Both entry points also work in Spyder. The experiment runner uses five CPU workers by default and writes into a separate `dynamic/rerun_*` directory. Completed stages are skipped when execution resumes. Change `WORKERS` in `dynamic/run_experiments.py` to adjust concurrency.

The Azure conversation trace is downloaded from the [Azure Public Dataset repository](https://github.com/Azure/AzurePublicDataset/blob/master/data/AzureLLMInferenceTrace_conv.csv) and verified against its SHA-256 checksum. To run offline, place the matching trace at `dynamic/azure.csv`.

## Repository structure

| Directory | Contents |
|---|---|
| `dynamic/` | Prediction-based admission, token-level capacity checks, and event-time state updates |
| `reference/` | Reference experiments under privileged-information admission |
| `laptop_measurements/` | RTX 3060 Laptop GPU measurements and calibration analysis |
| `recheck_fig2/` | Independent routing-illustration replication |
| `diagnostics/` | Exploratory training studies excluded from the formal baseline comparisons |

## Experiment data

| Table | Data source |
|---|---|
| 4–5 | `reference/results/main_results.csv`, `reference/results/s5_results.csv` |
| 6 | `reference/results/ablation.csv` |
| 7 | `dynamic/abl/summary.csv` |
| 8 | `reference/results/overhead.csv` |
| 9–10 | `dynamic/estimator_validation/metrics.csv`, `dynamic/gate_summary.csv` |
| 11 | `dynamic/marginal_cost/metrics.csv` |
| 12 | `dynamic/robustness/summary.csv` |
| 13 | `dynamic/hw/summary.csv` |
| 14 | `laptop_measurements/predictions.csv` |
| 15 | `dynamic/baselines/summary.csv`, `dynamic/paired_stats.csv` |
| 16 | `dynamic/dispatch/summary.csv` |
| 17 | `dynamic/trace/results.csv` |
| 18 | `dynamic/qos/summary.csv` |

The reference simulator uses realized output lengths for full-footprint admission and may expose projected server state at slot boundaries. Its results describe the privileged-information setting, not online dispatch performance. The dynamic simulator uses forecasts and observed progress for admission and exposes event outcomes only when their completion times are reached. PPO-C and PPO-B are independent adaptations; Llumnix-D evaluates the dispatch component without migration. Hardware sensitivity results are simulations, with calibration measurements from a single laptop GPU.

## Citation

Please cite the associated manuscript when using this work.

## License

PGS source code is distributed under the [MIT License](LICENSE). Third-party code retains its applicable license and attribution. The Llumnix dispatch extracts remain under [Apache-2.0](dynamic/dispatch/LICENSE-Llumnix); see [the dispatch documentation](dynamic/dispatch/README.md) for the upstream commits and adaptation details. The Azure conversation trace is obtained separately from its upstream dataset repository and is not redistributed here.
