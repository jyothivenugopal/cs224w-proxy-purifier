# Three additional review rounds

The user requested three more review-and-fix rounds after PR head `bb97ffb`.
Each round uses independent Claude Fable 5.2 and Gemini 4 Carbon reviews through Thanos.
Round three also includes reconciliation. Scores are model judgments, not course grades or proof of correctness.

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
See the [verifier checks](review-iterations-verifier-checks-2026-11-28.json) and [claim checks](review-iterations-claim-checks-2026-11-28.json).

Both independent reviews completed on `bb97ffb`. They identified the teacher-copy and budget-reuse contract gaps.
Claude rated the supplied verifier 7/10; Gemini gave no numeric score. Neither reported an error in the actual data.
Their source and alignment findings overlap the local fixes.
We retain the real eight-field alignment schema; a proposed seven-field replacement would omit the recorded KL diagnostic.
The original selection also includes the joint model, so a proposed four-variant-only key set would reject valid input.
Later rounds will review the revised scientific claims and final package.
