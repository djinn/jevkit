# Status

**Pre-alpha. Nothing in this repository is certified.**

The specification is `SPECS.md` v1.0. Every number, threshold and capability in it
is a target. This page records what is implemented, what is measured, and what is
still a promise - because a product that reports 94.1% Macro-F1 without saying
which encoder produced it is not reporting anything.

## Where the release gate stands

`make acceptance` runs the 22-check SPECS.md §36 checklist against a project built
from nothing. On a clean checkout of this repository it reports **18 / 22**: 18
pass, 0 fail, 4 blocked.

| Blocked check | Waiting on |
| ------------- | ---------- |
| Pretrained baseline evaluated | a zero-shot runner over the pinned checkpoint. The UltraBERT-150M pin exists (JEV-030) but the harness evaluates fine-tuned bundles, so nothing scores an untrained encoder on a frozen suite yet |
| Offline bundle signature and hashes verified | an operator signature; the builder verifies hashes and refuses to call an unsigned bundle a release artifact |
| Clean installation without network access | a wheelhouse inside the bundle; the runtime is standard library only, so no wheels exist to install from |
| Critical-class regression checks passed | a designated critical class (`--critical-class`); the harness refuses to invent one |

Blocked is not passed. A blocked line stays blocked until the artefact exists.

## What is implemented and tested

| Area | State | Evidence |
| ---- | ----- | -------- |
| Contracts (`jevkit-contracts`) | Implemented | `tests/unit/contracts` |
| Reference encoder, decision head, training, calibration | Implemented; reference encoder only | `tests/unit/kit/test_training.py`, `test_calibration.py` |
| Data import, inspect, leakage-safe split, manifest | Implemented (in `jevkit-bench`, used by `jevkit data`) | `tests/unit/bench`, `test_cli.py` |
| `jevkit.yaml` project contract | Implemented; refuses claims it cannot honour | `test_config.py` |
| CLI: doctor, init, data (import/inspect/split/review), train, evaluate, export, serve, quickstart, knowledge, monitor, shadow, status | Implemented | `test_cli.py`, `test_quickstart.py`, `test_knowledge_cli.py`, `test_shadow.py` |
| Local REST API (SPECS.md §22) | Implemented | `test_api.py`, `test_api_server.py` |
| SystemOne wire compatibility (`jevkit serve --systemone`, JEV-029) | Implemented; the wire format is Jev's, the answers are this deployment's classifier, and box questions and images are refused | `tests/unit/kit/test_systemone.py` |
| Interoperability measured against Jev (JEV-029) | 21 held-out examples, Jev 1.14 through OpenRouter: same request documents, accuracy 0.952 vs 0.524 for a 56-example reference-encoder model | [`docs/interop.md`](interop.md) |
| Observability metrics (§32) | Implemented; ten signals, three of them conditional | `tests/unit/kit/test_metrics.py` |
| Streaming sessions (§19.3) | Implemented; all seven acceptance rows exercised | `tests/integration/test_streaming_acceptance.py` |
| Compiled knowledge | Implemented, experimental, disabled by default | `test_compiler.py`, `test_knowledge_cli.py` |
| Drift detection (`jevkit monitor drift`) | Implemented; measured on an exported window, not a log | `tests/unit/kit/test_drift.py` |
| Shadow evaluation (`jevkit shadow`, §33) | Implemented; offline champion-challenger on an exported window | `tests/unit/kit/test_shadow.py` |
| Active learning (`jevkit data review`) | Implemented; four of the five §14.5 signals | `tests/unit/kit/test_active_learning.py` |
| Learned knowledge gate (`jevkit knowledge gate`) | Implemented; fitted per artifact version | `test_knowledge_cli.py` |
| Bench adapter contract, baselines, HTTP adapter | Implemented | `test_adapters.py` |
| Public suite licence review (JEV-038) | Done for the five P0 suites: licence read, SPDX recorded, revision pinned, redistribution verdict per suite (MNLI restricted). No transformation exists, so no suite is verified | `tests/unit/bench/test_licences.py`, [`docs/licences.md`](licences.md) |
| Task definitions (`benchmarks/`) | Implemented; six families, every task names its blocker | `tests/unit/bench/test_tasks.py` |
| Multilingual tasks (JEV-023) | Descriptors only; no number exists, the reference encoder is English-only | `benchmarks/multilingual/` |
| Repeated runs, bootstrap intervals, reports | Implemented | `test_runner.py`, `test_reports.py` |
| Data licence in every report (JEV-038) | Implemented: manifest → register → `unknown`, never assumed permissive; Markdown/HTML section, three CSV columns, JSON object | [`docs/benchmarking.md`](benchmarking.md), `tests/unit/bench/test_licences.py` |
| First public suite run locally (BANKING77) | Done through `--data` at the pinned revision: 3,080 test examples, Jevkit 0.8315 accuracy / 0.8649 Macro-F1 (target 0.95) with the reference hashing encoder. Not a registered suite: no reviewed transformation exists | [`docs/benchmarks/banking77.md`](benchmarks/banking77.md) |
| Offline bundle build and verification | Implemented | `tests/integration/test_offline_bundle.py` |
| Security controls | Implemented and tested | `tests/security/test_controls.py` |
| Python SDK (`from jevkit import DecisionEngine`) | Implemented; a shape over the served engine | `tests/unit/kit/test_sdk.py` |
| Leaderboard, Pareto front (§10.1) | Implemented; no verified suite to fill it | `tests/unit/bench/test_leaderboard.py` |
| Containers (§28) | CPU image specified and buildable; cuda/rocm refuse | `tests/unit/kit/test_containers.py` |
| Int8 weight quantisation | Implemented; reports size, error and decision agreement, never a speedup | `tests/unit/kit/test_quantization.py` |
| ONNX export | Not implemented; `jevkit export --format onnx` refuses with the ticket | JEV-025 |
| UltraBERT 150M checkpoint (JEV-030) | Pinned and verified: dmis-lab/UltraBERT-150M at `545ac9d9`, Apache-2.0, 151,032,576 parameters, four files hashed, CPU forward and backward passes run | [`docs/backbones/ultrabert-150m.md`](backbones/ultrabert-150m.md) |
| Qwen3-Embedding-0.6B pin (JEV-030) | Verified: `Qwen/Qwen3-Embedding-0.6B` at `97b0c614`, Apache-2.0, 595,776,512 parameters, four files hashed, 1024 dimensions, last-token pooling, loads through `transformers` with no remote code. Zero-shot BANKING77 0.6737 accuracy / 0.6679 Macro-F1, and a frozen-feature linear probe at 0.8912 / 0.8905 against 0.8315 / 0.8649 for the hashing encoder. A Jevkit head on its features, trained on the full 9,503 examples: 0.6247 accuracy / 0.7049 Macro-F1 against 0.8516 / 0.8737 for the same head on the hashing encoder, scored on all 3,080 test examples (paired loss 0.227 accuracy, interval 0.209-0.245), at 311 ms P95 against 15.7 ms. The head had not converged and a linear probe on the same features reaches 0.8905, so the gap is the fitting recipe | [`docs/backbones/qwen3-embedding-0.6b.md`](backbones/qwen3-embedding-0.6b.md) |
| UltraBERT 150M backbone in use | Loads a verified directory and produces 768-dim representations; the weights are a separate 760 MB download, MPS and CUDA are unverified, and no quality number exists for it | `tests/unit/kit/test_backbone.py`, `jevkit backbone status` |
| Backbones above 150M | Surveyed, and one measured: `UltraBERT-380M` loads (377,537,536 parameters, same tokenizer digests as the pin) at ~2× the RAM and 1,541 ms for a 77-candidate decision; nine further permissive checkpoints are listed with licence, context and pin-readiness. No quality number exists for any of them, so none is a substitute | [`docs/backbones/candidates.md`](backbones/candidates.md) |
| Class-collapse and divergence diagnostics (JEV-037) | Implemented: silent class, critical recall and validation divergence fail `jevkit evaluate`; lop-sided predictions and a best-epoch-not-last run warn. Thresholds are arguments, not constants | `tests/unit/kit/test_diagnostics.py` |
| Candidate encoding cache | Implemented in `jevkit serve` and the Python API: bounded LRU (512 texts, ~36 MB at 1024 dimensions) keyed by the candidate text after description substitution, per encoder instance, with hit/miss counters. Measured on Qwen3: 250 ms P50 / 323 ms P95 per decision, against ~2.4 s with the candidates re-encoded every request | `tests/unit/kit/test_candidate_cache.py` |
| Candidate descriptions (JEV-031) | Implemented: `descriptions` on the request, scored in place of the label name, carried through from SystemOne criteria. Order- and rename-invariance tested; paraphrase and ambiguity rows need the semantic encoder and are unmeasured | `tests/unit/kit/test_candidate_descriptions.py` |
| `jevkit backbone status` / `verify` | Implemented; the pin, its digests and what it does not prove, plus a hash check that exits 1 on a mismatch | `tests/unit/kit/test_backbone_cli.py` |

## What the numbers mean

* Every decision-quality number produced by this repository so far comes from the
  **reference hashing encoder**, not UltraBERT and not Qwen3. Reports say so in the
  text, in `--json`, and in `GET /v1/models`. The encoder measurements that do exist
  are zero-shot (no head), and say so.
* A pin is not a promotion: UltraBERT-150M and Qwen3-Embedding-0.6B are both pinned
  and both load. The head-level comparison exists on the full split and it does
  **not** favour Qwen3: 0.7049 against 0.8737 Macro-F1, a paired loss of 0.227
  accuracy that the interval says is not sampling noise. What the features carry and
  the sparse linear head extracts are two different numbers - a probe on the same
  frozen features reaches 0.8905 - so the next work is in the head's optimiser and
  epoch budget, not in swapping to a bigger encoder.
* Latency is measured on the machine that ran it. There is no certified laptop
  profile yet, so no latency figure here is a §37 acceptance result.
* Scoring a decision means encoding the question *and every candidate*: at 77
  candidates that is 694 ms per decision with the pinned 150M encoder, 1,541 ms with
  the 380M and 2,481 ms with Qwen3, against a 200 ms P95 target. Candidate-vector
  caching, not a smaller model, is what makes the target reachable, and it is now
  in the serving engine (`CandidateCache`): Qwen3 decisions measure 250 ms P50 /
  323 ms P95 with it. That still misses the 200 ms target, because the question
  encoding is the part that cannot be cached.
* Energy per decision is reported as `null`. Nothing measures it, and a plausible
  number in that field would be worse than an empty one.
* The 60-minute quickstart promise is a budget, not a measurement: the harness
  measures its own runs and reports the duration, and on the synthetic dataset
  that duration is seconds, not an hour.

## How this page is checked

Numbers on this page are produced, not remembered. On a clean checkout:

```console
$ make unit          # 888 passed
$ make integration   # 91 passed
$ make security      # 20 passed
$ make regression    # 8 passed
$ make acceptance    # 8 passed (the §36 checklist harness reports 18 / 22)
$ make lint          # 182 files clean
```

If those counts drift, the page is stale and the counts are what is wrong - not
the tests. `make doctor` runs the hardware diagnostics the quickstart shows.

## Known gaps

1. The UltraBERT checkpoint is pinned (JEV-030) but its 760 MB of weights are a
   separate download this repository does not ship. A zero-shot runner now exists
   and scored UltraBERT-150M on BANKING77 (0.1137 Macro-F1, against 0.6679 for
   Qwen3), so the gap is a *fine-tuned* baseline, not a measurement path. The §35
   reference workload (BANKING77-derived 500/200/500) still has not been run and
   the leaderboards have no verified suite to rank: every entry is a local run.
2. No fine-tuned pretrained baseline on the full split, therefore no "beats a
   transformer" claim. The BANKING77 run beats three statistical baselines, not a
   fitted head on neural features, and its Macro-F1 (0.8649) is below the §10
   target. The one head-level comparison that exists uses 1,500 training examples
   and favours the hashing encoder (0.7057 against 0.6351).
3. A fitted gate has only ever been fitted on synthetic, separable data, where the
   model is already right and every scale stays at zero. Whether compiled
   knowledge can move a score on a real workload is unmeasured, which is the
   §17.2 promotion question rather than a missing feature.
4. Drift is measured against a window the operator exports; there is no decision
   log, because §32 forbids logging customer content by default. Monitoring a
   deployment therefore means exporting requests from whatever is in front of it.
5. `/v1/metrics` reports confidence drift over two fixed windows of 32 decisions
   held in memory, not over a stored history: a restart forgets both. It is a
   serving-time signal, not the §33.1 drift report, which compares exported windows
   and is the one that recommends retraining. Training progress is read from the
   file `jevkit train` writes, so a serving process that was never pointed at a
   training directory reports nothing rather than 0%.
6. `make lint` prefers `ruff` and falls back to `scripts/check_style.py` (parse,
   unused imports, bare except, stray print) when it is not installed. The fallback
   is not a formatter and does not replace ruff on a machine that can install it.
7. The sparse linear head does not fit dense encoder features well. On the full
   BANKING77 split it scores 0.7049 Macro-F1 against 0.8737 for the hashing encoder,
   while a 60-epoch linear probe on the same frozen features reaches 0.8905. The
   cause is visible in the trained weights: the interaction term is built from the
   top 24 text components (18.7% of a dense vector's mass, 100% of a sparse one) and
   the shared block cancels in single-label softmax, so the head has 0 shared weights
   and ranks on a fifth of each embedding. The encoded-split
   memory problem is solved (packed arrays: 1.6 MB per example, 15 GB for 9,503
   examples, ~40 minutes to encode). The schedule - more epochs at ~5.5 minutes each,
   a learning rate for dense features, or a projecting first layer - is not.
