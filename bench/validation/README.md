# Matched CPU embedding validation · 29 December 2026

Six fresh blocks on one Ryzen 9 9950X3D, Windows 11 build 26300, Balanced. Eight fixed prompts repeated and truncated by warm.cpp, eight threads, one logical processor per core on V (96 MiB L3, 0x5555) or F (32 MiB, 0x55550000). The worker checks process affinity, topology and loaded modules and requests strict pool placement. No per-worker residency trace. All Windows pre/post CurrentMhz values were 4300, uninformative about effective clocks. No usable CPU temperature telemetry was available.

## What changed

Clean historical upstream is the archived source at 08c00f2becc85024ef5cb4d705e402bf9a65b0a0. Both builds follow bench/build.ps1 with Clang 23.1.7, znver5, RelWithDebInfo, OpenMP and llamafile on, CUDA and native tuning off. Model is EmbeddingGemma-2 BF16 GGUF. Model, worker, DLL and OpenMP hashes matched validation/pilot-manifest.json. The patched build adds bench/research.patch. Both patched conditions request exact K/V and BF16 row ownership. Fused processes eight requests together. MB1 enables full-model micro-batches of one. The upstream contrast measures the combined implementation including its logging. Comparing MB1 to patched fused better controls shared changes but still includes different code paths and logging.

Two pilot blocks gave between-block SDs of 1.97 and 9.35 percentage points at 24 tokens and 0.32 and 0.86 at 512 (V then F). Six new blocks are the smallest complete set of three-action permutations. Plugging the noisy pilot SDs into a six-block t interval suggested half-widths of about 2.1 and 9.8 points at 24 and 0.34 and 0.90 at 512, sufficient to investigate direction given the pilot magnitudes. This is a precision rationale, not a power guarantee. Pilot measurements are excluded.

Seed 7529950 shuffles all six action orders separately per CCD, balances CCD order 3/3, and uses all six length orders once, matched within a block. Each action starts a new process. One warm-up and two measurements per length yield 216 rows in 36 launches. The batch timer spans memory clearing through normalized extraction, excluding tokenization, startup and hashing. Pair within block and CCD using 100 × (1 − median MB1 ms / median reference ms). Average the six percentages equally. Intervals use mean ± 2.57058 SD / √6 (five degrees of freedom). These marginal intervals assume approximately independent, normal block effects. Shared machine state and serial dependence in one session may narrow them. No multiplicity adjustment, cross-day inference or claim of a universal crossover.

| Tokens | CCD | Mean reduction vs clean | SD (points) | 95% interval | Mean vs patched fused |
|---|---|---:|---:|---:|---:|
| 24 | V | −28.21% | 2.19 | −30.51 to −25.91% | −31.17% |
| 24 | F | −35.99% | 2.38 | −38.49 to −33.50% | −40.19% |
| 128 | V | −4.45% | 0.84 | −5.34 to −3.57% | −3.50% |
| 128 | F | −0.23% | 1.04 | −1.32 to 0.87% | −1.04% |
| 512 | V | 12.47% | 0.36 | 12.09 to 12.86% | 13.24% |
| 512 | F | 17.27% | 0.46 | 16.78 to 17.76% | 17.55% |

Every block favored upstream at 24 and MB1 at 512 on both CCDs. Exploratory 128 was slower on V and inconclusive on F. No new cache counters were collected. Timing alone cannot identify a cache mechanism.

## Output checks

Every timed input hash matched the captured token IDs for that length. Both repeat hashes for each sequence matched the saved final float32 bytes. Vectors were finite, unit-normalized within 1e−5 and stable across blocks and CCDs. Patched fused matched upstream on all three lengths. MB1 matched all eight upstream vectors at 128 and 512. At 24, none matched. Over eight distinct 768-component vectors the largest absolute component error was 0.000418596, maximum per-vector RMSE 0.000111450, maximum relative L2 error 0.00308860 and minimum cosine 0.999995230. Relative L2 divides difference norm by reference norm to avoid unstable near-zero component ratios.

On V, a separate diagnostic driver held context capacity at 4096 and sequence capacity at eight. The eight clean upstream singleton token streams concatenated exactly to the fused input. Each singleton reproduced its MB1 vector byte for byte. With full-model mode held on, changing just group size from one to eight restored all eight upstream fused vectors. Logs confirm eight groups versus one. Disabling both exact K/V and row ownership requests together retained all eight MB1 outputs. Altering the other seven prompts preserved the first vector in each strategy in this test. Execution shape therefore suffices to reproduce the discrepancy even on clean upstream. Floating-point or kernel-order effects remain plausible. No individual operation was isolated and no downstream retrieval equivalence or general correctness is established. The historical 1,010 exact K/V comparisons remain separate.


## Reproduction

See the [repository instructions](../../README.md). The archived estimates are in [summary.csv](../../validation/results/summary.csv).
