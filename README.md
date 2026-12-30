# Workload-Dependent CPU Embedding Inference on the AMD Ryzen 9 9950X3D

Research software and data · v1.0.0 · Richard Perez Jr. · St. John's University

This independent research preprint accompanies a source-available software and data release. The [rights and attribution guide](LICENSE.md) lists the terms for each artifact.

The AMD Ryzen 9 9950X3D has two eight-core chiplets with different cache capacities and frequency characteristics. I studied how processor affinity and the grouping of requests affect EmbeddingGemma 2 inference in llama.cpp and GGML. Two historical sweeps produced 21,600 timings. The second supplied 8,640 timings for supervised scheduling. On three held-out lengths, a joint tree policy achieved a geometric mean speedup of 1.016 times relative to patched fused execution. Its worst slowdown was 2.367%, compared with 16.508% for a heuristic. The chiplet predictions tied in all 36 decisions. Leaving out each length in turn raised the worst slowdown to 33.928%. In a separate comparison with clean historical upstream, six paired blocks yielded 216 timings. Processing eight requests one at a time reduced mean relative batch latency at 512 tokens by 12.47% on the V-Cache chiplet and 17.27% on the frequency chiplet. At 24 tokens, latency rose by 28.21% and 35.99%, respectively. At 24 tokens, all eight output vectors matched clean upstream run individually but differed from upstream run as a batch. These results establish a workload-dependent tradeoff on one processor. The arithmetic cause of the differences, retrieval impact and transfer to other systems remain open.

[Preprint](paper/preprint.pdf) · [Extended report](paper/extended.pdf) · [Methods and intervals](bench/validation/README.md) · [Scheduler audit](analysis/policy/README.md) · [Rights](LICENSE.md)

## Start with the evidence

![Paired contrasts against clean upstream](figures/latency.png)

Positive values indicate less latency for eight requests processed sequentially through the full model (MB1). Bars around the points are marginal 95% t intervals over six paired blocks. For the exploratory 128-token comparison V was slower and F was inconclusive. There is no estimated universal threshold.

| Question | Inputs | Result and scope |
|---|---|---|
| How did scheduling options evolve? | data/overnight.csv (12,960 timings), analysis/policy/observations.csv (8,640) | Two historical sweeps, 21,600 rows. Only the second supplies the final scheduling grid. |
| What changed inside the patched engine? | data/slice.csv, factor.csv and effects.csv in data | Historical 512-token reductions of 14.9% V and 18.8% F against matched patched fused, eight requests on eight cores. |
| Did exact-length K/V preserve outputs? | data/kv.csv, kv_summary.json, attention.csv and kv.patch in data | 1,010 historical byte matches. This archive retains digests and timings. The original saved vector corpus for this separate test is excluded. |
| How sensitive is scheduling? | analysis/policy/metrics.csv, comparators.csv, fold_summary.csv and fold_predictions.csv | The fixed split and the twelve folds share data. All 36 placement predictions tied on the original split. Choosing F first explains its placement. |
| What changes against clean historical upstream? | validation/timed/raw.csv and the per-process directories | 216 separate timings. See validation/results/blocks.csv and summary.csv for all three paired contrasts. Two excluded pilot blocks are summarized separately. |
| Are the vectors interchangeable? | validation/shape, validation/results/errors.csv and diagnostic.csv | At 24 tokens the clean singleton bytes reproduce MB1. Neither a kernel-level cause nor retrieval equivalence follows. |

![Worst slowdown by evaluation design](figures/scheduler.png)

## Reproduce from files without inference

Use a disposable checkout or copy and start at the repository root. Use 64-bit Python 3.13 (recorded 3.13.18). The first two commands need only the standard library. The analysis expects a new results directory. It validates input hashes, output hashes, grouping, process order, finite values and norms. The next commands rebuild figures and historical summaries and may replace derived files in the copy.

~~~text
python verify.py
python bench/validation/analyze.py validation/timed validation/shape local-runs/recheck
python -m pip install -r requirements.txt
python figures.py
python analysis/replay.py
cd analysis/policy
Rscript --vanilla audit.R
~~~

Compare recheck/summary.csv, blocks.csv, errors.csv and diagnostic.csv under local-runs with validation/results. The R audit uses R 4.6.2, rpart 4.1.27 and jsonlite 2.0.0. It refits on saved measurements only. The archived Python training and live demo environments are outside this distribution. The four original manuscript illustrations are supplied in the source package. figures.py renders Figures 5 and 6 from saved estimates. analysis/replay.py regenerates a separate historical effects plot and checks archived summary inputs.

## Reproduce the controlled hardware protocol

The following steps are only for new collection on a matching Windows system. They are unnecessary for offline review. Return to the repository root. Requirements include a 9950X3D with SMT enabled and the recorded Windows topology, Git, PowerShell, tar, CMake 4.5.2, Ninja, Visual Studio Build Tools with C++ and Windows SDK, Clang 23.1.7 and the LLVM OpenMP runtime libomp140.x86_64.dll in System32. Use a short path, a clean environment and the Balanced plan. Acquire [llama.cpp](https://github.com/ggml-org/llama.cpp) with commit 08c00f2becc85024ef5cb4d705e402bf9a65b0a0 and [EmbeddingGemma 2 BF16 GGUF](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/tree/6ea3e3a309d12a4779cfda98b8c19800d2d5da71) separately under the applicable terms. Verify the model SHA-256 against validation/pilot-manifest.json. Set LLAMA_REPO and EMBEDDING_MODEL to the local checkout and GGUF file. Use fresh sibling output directories.

~~~powershell
$pair = Join-Path (Get-Location).Path '../x3d-pair'
$model = $env:EMBEDDING_MODEL
./bench/build.ps1 -Repo $env:LLAMA_REPO -Destination $pair
python bench/validation/run.py $pair $model ../timed validation/pilot-manifest.json
python -B bench/validation/probe.py $pair $model ../timed ../shape
python bench/validation/analyze.py ../timed ../shape ../results
~~~

Run one command at a time and stop on any error. build.ps1 archives the base revision twice and applies bench/research.patch only to the patched copy. Never stack data/kv.patch on top. The archived run script requires exact binary identities by default. Local rebuilds can differ due to build paths, timestamps and tool versions. For a separately labeled local replication, after reviewing both local builds and the model, use the following command to record their identities, then supply ../local-manifest.json as the last argument to run.py instead of the pilot manifest. This changes the binary reference, so record the difference and keep the results separate.

~~~powershell
python local_manifest.py $pair $model ../local-manifest.json
~~~

The original smoke-test drivers bench/control.py and bench/check.py concern the pilot. The six-block comparison uses bench/validation only. The uppercase V and F refer to the 96 and 32 MiB L3 chiplets. The worker pins one logical CPU per physical core. Context, batch and micro-batch capacities are 4,096 tokens for eight requests. Timed lengths share a process. Analysis pairs within each block, action, placement and length before comparing actions. Effective clocks, die temperature and worker-by-worker residency were unavailable.

## Archive boundaries

validation/timed/manifest.json preserves the seed-generated order, hardware, build and driver hashes. Each child contains timestamps, hashes, final little-endian float32 normalized vectors, Windows power snapshots and a filtered shape trace named err. validation/shape contains the diagnostic settings, raw int32 token IDs, samples and vectors. The diagnostic compile command with host paths is omitted. probe.py reconstructs it. Pilot records do not contribute to the six-block estimates. All timings concern warm CPU text embedding, excluding startup and tokenization.

The integrated patch is a research snapshot, including exploratory paths. Requesting a kernel switch does not demonstrate that it ran. The separately reviewed upstream BF16 issue and proposed fix are outside this release. Historical execution order and missing upstream grid cells limit causal claims. There are no cross-machine, generation, retrieval-quality or deployment guarantees. See the manuscript for AI assistance and the limits of the archived evidence.

Cite Richard Perez Jr., *Workload-Dependent CPU Embedding Inference on the AMD Ryzen 9 9950X3D*, version 1.0.0, research software and preprint. See CITATION.cff. No persistent identifier has been assigned.
