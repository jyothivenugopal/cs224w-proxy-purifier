# Three additional review rounds

The user requested three more review-and-fix rounds after PR head `bb97ffb`.
Each round uses independent Claude Fable 5.2 and Gemini 4 Carbon reviews through Thanos.
All three rounds completed; round three also includes reconciliation. Seven review stages finished successfully.
Scores are model judgments, not course grades or proof of correctness.
See the [completion receipt](review-iterations-thanos-2026-11-28.json).

## Round 1 — Record consistency

The first review covers the compact verifier at `bb97ffb`, its complete tests, and the reproduction guide.
Local checks found four gaps in what the verifier rejects. They found no corresponding error in the published results.

- Teacher-only predictions must match across architectures for each dataset, split, seed, and rate.
- A reused budget head must reproduce its original prediction vector on every node.
- Standalone verification must check diagnostic provenance and require the complete source snapshot.
- Recorded alignment statistics must contain the full producer field set.

The existing archive has 315 matching teacher-copy pairs and 746 matching reused-head vectors.
Its source records and alignment fields also pass the new checks.
The counterexamples rebuild derived hashes and scores while retaining the external selection bytes.
These tests check record consistency. They cannot prove the historical truth of an entirely rewritten experiment.

The guards also check reused metadata, teacher head identity, and consequences of an exact training-history prefix.
All 152 uncapped partners reproduce their original metadata and predictions.
We rejected a suggested validation-loss guard: checkpoints use stopping loss, and 40 valid refits have worse validation loss.
A positive regression preserves that behavior. The verifier checks stopping loss instead.

All 233 tests passed; four CUDA checks skipped. Thirteen constructed inconsistencies now fail at the intended guards.
Six further regressions reject integer substitutes for boolean refit flags. A CRLF test checks exact source-byte capture.
The unchanged real archive passes all 6,300 records and the external selection check.
A separate audit checked 129 scientific claims without finding an error.
See the [verifier checks](AUDITS.md) and [claim checks](AUDITS.md).

Both independent reviews completed on `bb97ffb`. They identified the teacher-copy and budget-reuse contract gaps.
Claude rated the supplied verifier 7/10; Gemini gave no numeric score. Neither reported an error in the actual data.
Their source and alignment findings overlap the local fixes.
We retain the real eight-field alignment schema; a proposed seven-field replacement would omit the recorded KL diagnostic.
Rounds two and three reviewed the revised scientific claims and final package.

## Round 2 — Scientific claims and TA reply

Both reviewers completed on `e83351c` and found no numerical mismatch.
Claude rated study quality 7/10, incremental value 3/10, and the supplied TA draft 6/10. Gemini supplied no numeric scores.
Those scores describe the frozen draft, before the following changes.

The revised reply includes both proxy deficits and all four signed macro-F1 comparisons.
It gives the pairing contrast’s magnitude and limits the budget bound to WikiCS.
The analysis scopes its opening to WikiCS and explains dependence in the Cora sign tally.
Thirty-one targeted checks confirmed the revised baseline and scope statements.

We added absolute graph baselines and the saved KL and joint-objective diagnostics.
Full has lower mean KL and combined evaluation loss than no-KL in every group and pool, despite higher per-node MSE.
This clarifies the objective tradeoff; it does not establish convergence or a semantic-transfer mechanism.
We did not adopt a causal reading of the shuffled/full margin ratio or treat mean feature variance as the KL result.

A local archive now preserves 18,596 raw files outside the worktree, with full SHA-256 checks.
The archive protects against worktree deletion, not device failure. It does not make raw tensors available through the compact PR.

One initial round-two packet included prior scores because a section heading had changed.
We stopped that attempt, preserved its artifacts, removed the section, and ran a fresh independent pair.
The stopped attempt does not count toward the requested three rounds.

The third round reviewed these changes and the final code together.


## Round 3 — Final review and checks

Both independent reviewers and reconciliation completed on `0618973`. None found a blocker or an error in the supplied result values.

| Review | Code and evidence | Bounded science | TA readiness |
|---|---:|---:|---:|
| Claude | 8/10 | 8/10 | 8/10 |
| Gemini | 8.5/10 | 9/10 | 8.5/10 |
| Reconciliation | about 8/10 | 8–8.5/10 | about 8/10 |

These were text-only reviews. The models did not run tests, inspect raw tensors, or view figure pixels.
Their packet contained the verifier, focused tests, loss excerpts, reports, and a retained facts table.
Some producer code, configurations, receipts, and derived data were outside that packet. Local checks address those omissions below.

The final TA draft now states that the WikiCS baseline gaps use validation-selected rates.
It states that the teacher-row pairing gain applies to full.
The constant-vector joint-loss comparison now names epsilon 1e−6 and says robustness to other values is untested.
The report carries the same caveat. The baseline's zero variance makes its finite KL penalty depend on epsilon.
We did not adopt predicted rank reversals at other epsilon values: the trained models' KL would change too.
Aggregate statistics also cannot establish how many coordinates dominate KL. That concentration remains unmeasured.

A further 360 checks reproduced the derived objective tables and checked the final TA scope.
The [claim receipt](AUDITS.md) binds the final draft and report hashes.
The [record audit](AUDITS.md) found no mismatch:

- All 315 teacher-copy pairs match across the recorded epoch, cap, stopping-loss, selection, head, and prediction fields.
- All 168 refits with unchanged best epochs retain their original losses and predictions; 16 had originally reached the cap.
- All 346 refits with later best epochs strictly improve stopping loss.
- All 7,350 alignment rows satisfy the checked ranges; matching baseline pools and teacher variances agree.
- All 210 pairs with identical initial states have identical saved initial statistics.
- All 2,940 shared arrays across 420 raw prediction archives match in both dtype and value.
- All 16 original head selections match their validation losses and rate choices.
- Frozen code and records confirm lambda 0.001, evaluation mode, and shuffles restricted to training rows.

We corrected an earlier review-log statement about the original selection grid.
It has 16 groups across four head variants; it excludes joint.
Joint appears in the original results and uses the fixed backbone rate. A stricter selection-grid guard is valid future hardening.

The compact verifier still lacks some general guards for forged unchanged-best refits, teacher metadata, alignment ranges, and cross-job invariants.
Additional publish-path tests, selection error handling, and an explicit running-verifier identity check also remain optional improvements.
The current records passed the separate checks above; those checks do not add general rejection rules to the verifier.
Git history and producer evidence still support the later predictions; the selection anchor does not attest the entire experiment.

At `c25ff51`, the final prose and check receipts followed the frozen review input. No Python source or test had changed after `0618973`.
The 233-test run and clean-archive verification remain applicable through exact source and publication hashes.
No new benchmark training, inference, or classification scoring ran during these three rounds. All numerical results and figures remain unchanged.

Fresh data, the shuffled no-KL arm, and validation-chosen alignment schedules remain research gaps.
The TA reply is ready as a bounded summary of this study and remains unsent. PR #9 remains open.

Later cleanup removed unused test imports and generated files, shortened prose, and bundled the historical [audit receipts](AUDITS.md).
Production code, results, figures, and test bodies remain unchanged. The [validation record](followup-validation-2026-11-28.json) records the new 233-test run.
