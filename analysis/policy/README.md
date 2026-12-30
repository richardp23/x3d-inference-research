# Retrospective audit of the historical scheduler

This audit predates the separate clean-upstream comparison. Historical paths below describe provenance. The four audit inputs are distributed in this directory under their original filenames. The control study in [validation](../../bench/validation/README.md) did not measure an upstream scheduler grid.

**Disposition — retain as retrospective policy replay on one CPU. Withdraw any general bound on regressions or claim of learned chiplet selection.** The historical aggregate arithmetic checks out. Its most interesting limitation is that a strong-looking maximum regression depends on which sequence lengths were held out.

## Reproduce the audit

Run `Rscript --vanilla audit.R` from this directory, using R 4.6.2 with rpart 4.1.27 and jsonlite 2.0.0 as tested. The script reads four archived files, fits the models without loading serialized policies, checks all saved case-level predictions except the derived category text and checks all eight saved aggregate rows with R all.equal tolerance 1e-10. Both checks passed. Running it replaces only derived outputs here. This verifies the computation on archived measurements. No model inference was rerun.

| Archived source relative to the research root | SHA-256 |
|---|---|
| artifacts/final-part2-ml/observations.csv | 2195C9C24FEC7EDE21C34218E5B3C424116070834B908AA5730F6D91A727E722 |
| artifacts/final-ml-policy/predictions.csv | C7ED777215B6B5E678BAC215787D601A6BD86B789E2D1F7681343F57F7B7651D |
| artifacts/final-ml-policy/metrics.csv | A8FD22DB4792DDFC6BF69EC1B7D7CC52C13C0A1040A9081477AE3CC9560B3D12 |
| artifacts/ml-policy/splits.json | D4529545DA9A940D49A8D25C6A53BE14322C13C6B18C090B4B7C0E5657FABF91 |

The historical implementation is in artifacts/final-ml-policy/evaluate.R. The audit uses a fresh implementation of its model specifications and checks results against the archived CSVs. Additional analyses were designed after seeing these data. They are exploratory and should be frozen before any new collection.

## What the measurements represent

The archived run_part2.ps1 requests the BF16 EmbeddingGemma-2 GGUF, exact K/V and BF16 row ownership for every patched action. It requests 1, 2, 4 or 8 cores on either the V or F CCD using alternating logical CPU masks. Configuration labels document intent. They do not establish effective clocks, actual cache residency, worker placement or binary identity. The sweep/warm.cpp timer surrounds memory clearing, encoding, synchronization, extraction and normalization of all embeddings. It excludes process startup, model loading, tokenization and output hashing. No live decision, migration or queue cost enters these comparisons.

* **Critical — missing control.** The progress file ends at 240 of 272 planned process configurations or 8,640 of 9,792 timing rows. The 32 missing configurations are exactly the upstream grid. No upstream effect can be estimated here.
* **Major — clustered timing and order.** One process per configuration, 12 ascending sequence lengths, two warmups then three consecutive measurements per length. These give 2,880 medians. The script schedules V before F within each core count and fused before variants. Temperature, time, process state, sequence order and action can be confounded. Three repeats cannot estimate variation across clean launches, days or machines. No confidence interval for those populations is warranted.
* **Major — incomplete output evidence.** The collector matches the first output hash after the input hash and drops all remaining output hashes, the input hash and timestamp. Every cell has a consistent first hash across repeats. Seven of 36 request-count and length groups have two first hashes across configurations. For 2 requests this affects 48 tokens, for 4 it affects 24 and 48, and for 8 it affects 8, 12, 24 and 48. All seven are training groups on the original split. At 8 requests and 8 tokens the first hash changes with microbatch size. Neither error magnitude nor equivalence of the whole batch follows. Refit after excluding those groups yields 1.01937× and 2.913% worst regression for the joint tree (hash_filtered.csv). Retain every sequence's normalized vectors and input IDs in a controlled rerun, then check absolute error, cosine distance, finite values and exact bytes separately.
* **Major — split reuse.** Each original fit excludes lengths 64, 65 and 192 from training, including winner generation, fixed strategy and heuristic selection. The split covers all request counts on both sides despite the JSON field held_out_requests. The earlier artifacts/ml-policy/train.R uses those same held lengths. HEURISTIC_POLICY.md records prior exploration of the full earlier sweep. No row overlap within this fit was found. Related workload shapes, process history and model choices are shared, so this is interpolation on a familiar grid. There is no independent confirmation set.

## Arithmetic and alternatives

Each starting case is one CCD × cores × requests × length. Use the geometric mean of patched fused milliseconds divided by selected milliseconds over 72 equally weighted cases. Worst regression is the maximum of 100 times (selected / patched fused minus one). Mean and p95 regret use the minimum measured median on the starting CCD for local policies and across both CCDs for joint policies. Those references differ. A retrospective minimum can be optimistically biased by noise. The p95 of case regrets is unrelated to request tail latency.

| Policy | Geometric mean speedup | Worst regression | Faster / equal / slower |
|---|---:|---:|---:|
| Historical heuristic tuned by CCD and request count | 0.97748× | 16.508% | 25 / 0 / 47 |
| Local tree | 1.00540× | 2.367% | 16 / 44 / 12 |
| Joint tree | 1.01621× | 2.367% | 44 / 22 / 6 |
| Always F, fused | 1.00795× | 12.116% | 32 / 36 / 4 |
| Always F, tree | 1.01621× | 2.367% | 44 / 22 / 6 |
| Always V, tree | 0.99470× | 6.127% | 13 / 22 / 37 |
| Local fixed cap 4 selected for geometric mean | 1.00688× | 3.224% | 33 / 0 / 39 |

See replayed.csv and comparators.csv. The heuristic maximum is 74.0780 vs 63.5817 ms for V, 8 cores, 4 requests at 65 tokens. The joint maximum is 342.7570 vs 334.8313 ms for F, 2 cores, 2 requests at 192 tokens. These are maxima at different cases. The historical fixed strategy minimized arithmetic mean milliseconds, selecting cap 1. Optimizing the geometric mean on the training set selects cap 4, which beats the local tree in geometric mean on this split with a worse maximum. This undercuts a blanket advantage over fixed strategies.

The regressor ties **all** eligible actions within each test case (7, 10 or 13), then ties both CCD candidates in all 36 decisions. First-in-order chooses F. The classifier can still split on CCD for execution choice. Its F decisions yield 1.00819× vs patched F fused, with 8 faster, 22 equal and 6 slower among 36. Joint mean regret is 1.50388%. Each joint outcome is reused against two starting placements. The same benefit is available by pinning to F and using its execution tree. An assumed constant 4.574 ms charge on V-to-F changes alone would erase the overall geometric mean benefit against the two starting placements. This is a sensitivity calculation, with no measured migration cost.

## Stress tests

Using one repeat index throughout each refit and evaluation gives 1.01615–1.01833× and 2.367–3.029% worst regression for the joint tree (repeat_sensitivity.csv). These are sensitivity ranges only. Omitting 192 from scoring the original local tree leaves 1.00097× over 48 cases.

![Maximum regression per omitted length with separately refitted policies](folds.png)

Each of 12 folds trains on 11 lengths and evaluates the omitted one. Each point is the largest regression over 24 starting cases. Negative values mean all cases improved. Across the 288 starting cases the joint tree gives 1.01576× with **33.928%** maximum regression. The regressor again ties the two candidates throughout. At 12 tokens, F, one core and four requests, win6 with one request per microbatch takes 111.3007 ms vs 83.1047 ms fused. The three timings for each are disjoint and the retained first hash agrees. A training-tuned threshold choosing fused below the cutoff and full_mb_1 otherwise gives 1.01368× and **5.384%** maximum regression. Each fold chooses the cutoff minimizing geometric mean latency from its training lengths plus infinity. See fold_predictions.csv, fold_summary.csv, length_sensitivity.csv and the vector figure folds.pdf. The folds share training data and the threshold family was proposed retrospectively. None of these maxima is a safety guarantee.
