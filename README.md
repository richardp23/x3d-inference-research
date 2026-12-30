# X3D Inference Research

**Inference beyond core count.**

On one AMD Ryzen 9 9950X3D, processing eight embedding requests one at a time **raised batch latency at 24 tokens and reduced it at 512 tokens** on both chiplets. This independent study uses EmbeddingGemma 2, llama.cpp, and GGML to ask when CPU affinity and request grouping help, and when they change the output.

[**Read the preprint**](https://github.com/richardp23/x3d-inference-research/releases/download/v1.0.0/X3D_Preprint_v1.0.0.pdf) · [**Research release v1.0.0**](https://github.com/richardp23/x3d-inference-research/releases/tag/v1.0.0) · [**Reproduce the analysis**](#reproduction)

[Research](#research) · [Performance](#performance) · [Architecture](#architecture) · [Experimental method](#experimental-method) · [Findings and limitations](#findings-and-limitations) · [Artifacts](#artifacts) · [Citation](#citation)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/readme/chiplet-topology-dark.png">
  <img src="figures/readme/chiplet-topology-light.png" width="800" alt="Conceptual AMD Ryzen 9 9950X3D topology. Two eight-core chiplets have 96 MiB of L3 on the V-Cache CCD and 32 MiB on the frequency CCD.">
</picture>

**21,600** historical timings across two sweeps, including **8,640** in the final scheduling dataset. Separately, **216** clean-upstream validation timings across **six** paired blocks. An earlier exact-length K/V experiment recorded **1,010** bit-identical comparisons.

## Research

The 9950X3D has two eight-core chiplets with different cache capacities and frequency characteristics. More L3 can help when reused data stays resident. Smaller request groups change the shapes passed to GGML and can change how often work is dispatched. The combined effect depends on what the model does at a given length. This study varies chiplet placement and execution shape on the same processor and measures both latency and output agreement.

## Performance

### Clean-upstream validation

**MB1** processes eight requests sequentially through the complete model. The baseline is one fused batch of eight on clean historical upstream llama.cpp at the [pinned commit](https://github.com/ggml-org/llama.cpp/commit/08c00f2becc85024ef5cb4d705e402bf9a65b0a0). The contrast includes the implementation and logging differences between the two builds.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/readme/latency-reversal-dark.png">
  <img src="figures/readme/latency-reversal-light.png" width="800" alt="Mean latency reduction for MB1 versus clean upstream fused, with marginal 95% intervals. Both CCDs were slower at 24 tokens and faster at 512. At 128 tokens, V-Cache was slower and the frequency CCD interval crossed zero.">
</picture>

| Tokens per request | V-Cache CCD | Frequency CCD |
| ---: | :--- | :--- |
| 24 | **28.21% slower** | **35.99% slower** |
| 128 | 4.45% slower | 0.23% slower, inconclusive |
| 512 | **12.47% faster** | **17.27% faster** |

“Faster” and “slower” describe the percentage decrease or increase in batch latency. All six paired blocks agreed on the direction at 24 and 512 tokens on both CCDs. Whiskers show marginal 95% t intervals across the six block effects. The 128-token comparison is exploratory. The test estimates effects for these lengths on this system. See the [archived figure](figures/latency.png), [estimates](validation/results/summary.csv), and [interval method](bench/validation/README.md).

### Historical comparison inside the patched engine

In the earlier targeted test with eight requests on eight cores, singleton execution at 512 tokens reduced median latency by **14.9% on V-Cache** and **18.8% on the frequency CCD** against **matched patched fused execution**. The final scheduling dataset contains only patched actions because the planned upstream grid was uncollected. The controlled comparison above is a separate experiment. [Historical effects](data/effects.csv) · [Scheduler audit](analysis/policy/README.md)

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/readme/validation-architecture-dark.png">
  <img src="figures/readme/validation-architecture-light.png" width="800" alt="Controlled validation pipeline. A Windows runner and warm.cpp execute eight prompts on eight cores of one CCD, using clean upstream fused, patched fused, or patched MB1. Offline analysis compares the saved batch timings and output vectors.">
</picture>

[The worker](bench/warm.cpp) runs a fixed set of prompts, checks affinity, and requests strict placement. The controlled runner launches each of the three CPU paths separately. Patched fused and MB1 both request exact K/V and BF16 row ownership. The historical experiments also tested layer windows, which moved groups through successive bands of model layers and retained activations between windows. The scheduler audit replays decisions over historical measurements as a separate offline analysis.

### How the experiments evolved

1. **Profile warm embeddings.** Trace end-to-end latency back to CPU operations and graph shapes. Latency jumps near some sequence boundaries motivated inspection of attention dimensions.
2. **Allocate K/V at the exact length.** In the 257-token graph, the K/V width fell from 512 to 257 across all 24 attention operations. The separate historical experiment recorded 1,010 bit-identical embedding comparisons. [Attention dimensions](data/attention.csv) · [K/V patch](data/kv.patch)
3. **Test deterministic weight-row ownership.** The BF16 path requested fixed sets of weight-row tiles per worker. A later engineering check showed a passing historical test could still use dynamic dispatch. A requested switch alone cannot establish which kernel path executed. The separately reviewed BF16 candidate is a proposed fix outside this release.
4. **Compare layer windows with full-model micro-batching.** Activation slicing improved the window path, but the sliced six-layer implementation beat full-model micro-batching at the same group size in only one of 40 comparisons in a separate test. Full-model micro-batching avoided intermediate window handoffs. [Ablation data](data/factor.csv) · [Slicing comparison](data/slice.csv)
5. **Replay scheduling policies.** Use the final 8,640 historical observations to study action selection from cores, request count, and length. Audit the original split and alternate held-out lengths. [Policy inputs and results](analysis/policy)
6. **Add the clean upstream control.** Balance action order, preserve vectors, and control execution shape to separate batch latency evidence from numerical agreement. [Controlled protocol](bench/validation/README.md)

## Experimental method

The controlled comparison used one Ryzen 9 9950X3D on Windows 11, the Balanced plan, and the same EmbeddingGemma 2 BF16 GGUF for both builds. The worker selected one logical CPU per physical core on one CCD at a time. Six blocks cover the six action orders per CCD. Each action starts a fresh process, for 36 launches with one warm-up and two measured repeats per length. Two pilot blocks informed the design and are excluded from the reported estimates.

The timer covers memory clearing through normalized embedding extraction. Startup, tokenization, and hashing are outside the measured interval. Each block effect is a ratio of median batch latencies, paired by CCD and length. The six block effects carry equal weight. Shared machine state and serial dependence can affect the intervals. [Raw timings](validation/timed/raw.csv) · [Block estimates](validation/results/blocks.csv) · [Run order and hashes](validation/timed/manifest.json)

## Findings and limitations

**Execution shape changed the bytes.** At 128 and 512 tokens, all eight MB1 outputs matched clean upstream fused. At 24 tokens, none matched the fused upstream bytes. In a diagnostic on the V-Cache CCD, running each of the same eight inputs by itself on clean upstream reproduced its MB1 vector byte for byte. Keeping full-model mode and grouping all eight together restored the upstream fused vectors. This shows that execution shape can reproduce the discrepancy on clean upstream. The arithmetic cause and retrieval impact remain open. [Vector errors](validation/results/errors.csv) · [Shape diagnostics](validation/results/diagnostic.csv)

**The learned policy was sensitive to the split.** On the original held-out lengths, the joint tree achieved a **1.016× geometric mean speedup** against patched fused with a **2.367% worst slowdown**. When each length was held out in turn, the worst slowdown rose to **33.928%**. The chiplet predictions tied in all 36 original decisions, so the placement came from the tie-break. [Audit and comparators](analysis/policy/README.md)

![Worst slowdown by evaluation design for the historical scheduler](figures/scheduler.png)

**Cache and frequency effects remain unresolved.** The validation measured end-to-end timing on one processor and in one session. It collected no new cache counters, effective clock or die-temperature telemetry, or per-worker residency trace. A universal crossover, retrieval equivalence, and production scheduler behavior remain open.

## Reproduction

Use the [v1.0.0 source archive](https://github.com/richardp23/x3d-inference-research/archive/refs/tags/v1.0.0.tar.gz) for the exact research snapshot. The analysis runs against archived inputs. Fresh inference requires matching hardware and a separately acquired model.

### Replay from saved artifacts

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

### Collect new timings on matching hardware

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

## Artifacts

- **Manuscript** · [Preprint PDF](paper/preprint.pdf), [extended report](paper/extended.pdf), and [TeX source](paper/source.tar.gz).
- **Implementation** · [Integrated research patch](bench/research.patch), [standalone historical K/V patch](data/kv.patch), [two-build script](bench/build.ps1), and [validation drivers](bench/validation).
- **Measurements** · [First sweep](data/overnight.csv), [final scheduling sweep](analysis/policy/observations.csv), [controlled timings and run records](validation/timed), and [token IDs and diagnostic vectors](validation/shape).
- **Analysis** · [Historical replay](analysis/replay.py), [R policy audit](analysis/policy/audit.R), [validation analysis](bench/validation/analyze.py), [figure generation](figures.py), and [archived derived results](validation/results).
- **Environment and integrity** · [Python requirements](requirements.txt), [validation build and model hashes](validation/pilot-manifest.json), and [file manifest](SHA256SUMS).

The timed run directories include hashes, normalized little-endian float32 vectors, power snapshots, and filtered shape traces. The diagnostic archive includes raw int32 token IDs. The original historical K/V vectors, private profiling logs, binary builds, and model weights remain outside this distribution.

## Citation

Richard Perez Jr. (St. John's University). *Workload-Dependent CPU Embedding Inference on the AMD Ryzen 9 9950X3D*. Version 1.0.0, independent research preprint and research software.

[Citation metadata](CITATION.cff) · [Research release](https://github.com/richardp23/x3d-inference-research/releases/tag/v1.0.0) · [Rights and attribution](LICENSE.md)

The preprint is an independent working paper. Its implementation and AI disclosure describes how OpenAI Codex assisted with experimental design, implementation, analysis, figures, and writing. The author directed the experiments and is responsible for the interpretation, attribution, and manuscript.
