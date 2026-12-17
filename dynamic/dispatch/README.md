# Table 16 | PGS and Llumnix dispatch
Use Python 3.10 or later and install the dependencies from `../requirements.txt`. Extract the directory. Run in order from this folder using fresh processes. Scripts replace the supplied result files. The first run downloads the verified Azure CSV or place it locally as azure.csv as specified in run_trace.py.

    python run_ae.py
    python run_dispatch.py
    python summarize.py

artifact_runs.csv is primary. paired.csv independently checks the main-branch implementation. Each file includes 51 PGS runs on matching inputs. Do not count the repeated PGS runs as new evidence. The SHA-256 field covers arrivals, prompts and forecast maps. Within each pair the entire workload comes from the same seed or the identical Azure file. greedy.csv is a reference for comparison with Table 15. No model fitting or GPUs needed.

## Original code and changes
Sun et al., OSDI 2024, pp. 173–191. https://www.usenix.org/conference/osdi24/presentation/sun-biao
Upstream https://github.com/AlibabaPAI/llumnix. Apache 2.0 in LICENSE-Llumnix. The extract scripts operate on the public source. Only the listed code paths are used.
* osdi24ae 92f6f9d5cbd6eb4f7a6692789042cc21c29b1a03. artifact.py retains the normal-priority dispatch_load and sorting bodies from vllm/core/request_scheduler.py and load calculations from vllm/instance_info.py. ae.py supplies per-server records and replaces the distributed runtime and scheduler initialization.
* main 3fb6c0376b3b186a73f722abda8c410653d49d8e. upstream.py contains the extracted load, filter, sorting and selection routines. Dependency shims replace service-specific types. Each request uses top-k=1, busy threshold 0 and defragmentation off. The fallback for an empty candidate set was never invoked.

To regenerate source extracts in a separate copy, clone the upstream repository, fetch osdi24ae, check out the main hash above, then run python extract_ae.py REPO_PATH and python extract.py REPO_PATH. Git history must include the specified artifact commit.

One block represents one token of KV in our simulator. Free capacity excludes resident KV. Waiting demand includes pending prefill prompts, queued prompts, saved KV on hold and prompts assigned earlier in the current slot. Each request has a unique session, neutral priority and arrives in original order. New placements immediately update the chosen queue. We isolate the dispatch decision. No live migration, autoscaling, priority control or actual vLLM execution. Wall-clock measurements of a deployed system cannot be inferred. The two branches implement equivalent scores under these settings. No authorship or endorsement of these adaptations by the Llumnix team is implied.
