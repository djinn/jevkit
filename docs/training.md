# Training

```bash
jev train --profile quickstart --resume auto
jev evaluate --split test
```

## What is trained

The encoder is frozen and the decision head is fitted. With the reference

encoder (`reference-hashing`) the head is a linear model over question-conditioned
candidate features; with UltraBERT - once JEV-002 pins a checkpoint - it is a
head over encoder states. Nothing in the training loop changes between the two;
the encoder is a parameter.

The decision problem is candidate scoring, not classification: the head sees the
question and each candidate decision, and scores them. That is what lets the API
accept a candidate set it has never seen, and why a closed label set is needed
only for training.

## Reproducibility

* `training.seed` (default 42) seeds head initialisation and shuffling.
* Feature hashing is crc32-based, not `hash()`-based, so indices are stable
  across processes.
* The IDF table is fitted on the **train split only**. Fitting text statistics on
  validation or test text is the quietest way to leak a test set into a model.
* The same data, seed and profile produce the same temperature and the same
  probabilities. `tests/regression` freezes these numbers for one dataset.

## Calibration and abstention

After training, temperature scaling is fitted on the validation split and an
abstention threshold is chosen against `decision.target_selective_risk` (default
0.05). Three outcomes are reported, and the third is the one to read carefully:

* `fitted: true`, `satisfied: true` - the threshold meets the target risk.
* `fitted: true`, `satisfied: false` - no threshold reaches the target; the report
  says so and `GET /v1/models` repeats it.
* `abstention_threshold: 0.0` - nothing on the validation split was confident
  enough to be wrong, so the deployment will never abstain. On a separable
  dataset that is a property of the data, not a defect, and every report that
  shows such a threshold also says what it means.

Accuracy counts an abstention as an incorrect answer; selective accuracy does not.
`jev evaluate` prints both, so a model that answers 40% of traffic cannot look
accurate by staying silent.

## Resuming

Checkpoints are written to `artifacts/checkpoints/checkpoint-epochNNN.json` after
every completed epoch, so an interrupted run resumes from the last epoch that
finished rather than from the last one that happened to improve the score.

* `--resume auto` (default) resumes from the newest checkpoint and says which
  epoch it resumed from; with no checkpoint it trains from the initial weights
  and notes that instead of failing.
* `--resume required` fails when there is nothing to resume.
* `--resume never` always starts fresh.

Resuming a run that has already completed its epoch budget is refused, because
there is nothing left to do: `checkpoint checkpoint-epoch003.json already
completed epoch 3 of 3`.

## Budgets

`--max-minutes` caps a run. When the budget is exhausted training stops at the
last completed epoch and reports that it stopped early; the checkpoint is usable,
so resuming later continues from where it stopped rather than from the start.

A profile's own budget (see [hardware.md](hardware.md)) applies when
`--max-minutes` is not given.

## Where the artefacts go

| Path | Contents |
| ---- | -------- |
| `model/` | head, calibration, decision schema, encoder state, audit report, manifest |
| `artifacts/training_history.json` | per-epoch losses and validation scores, profile, seed, notes |
| `artifacts/checkpoints/` | resumable epoch checkpoints |
| `artifacts/evaluation.json` | the last `jev evaluate` report |

`model/` is **replaced**, not merged, on every training run: an artefact that is
no longer produced must not linger unverified. The manifest is written last, so an
interrupted export has no manifest and fails to load rather than loading partially.

## Reading the output

```
Training claims (quickstart profile)

  epoch 1: loss 0.2876, validation macro-F1 1.0000, 0.00s
  epoch 2: loss 0.0153, validation macro-F1 1.0000, 0.00s
  epoch 3: loss 0.0103, validation macro-F1 1.0000, 0.00s

Model version: jev-1.0-20261130200550
Parameters: 538
Training examples: 42 (validation 6)
Best epoch: 1 (validation macro-F1 1.0000)
Temperature: 0.177452
Abstention threshold: 0.0
```

`Best epoch: 1` with three epochs is not a bug: the score stopped improving, so
the best weights are kept. `Temperature` is the fitted scalar - 1.0 means the
scores needed no correction, and `artifacts/training_history.json` records the
log-loss before and after fitting so the correction is visible rather than
implied. `fitted: false` means there was no validation data to fit on, and the
report says that instead of presenting an unfitted temperature as calibration.

## When the model does not learn

The first thing to check is not the learning rate.

1. `jev data inspect` - contradictory questions (same text, two labels) put a hard
   ceiling on accuracy, and no model can fit both.
2. Label imbalance - `jev data inspect` reports the ratio; class weighting is on,
   but a class with three examples cannot be learned.
3. Dataset size - below the profile's floor, results are unstable and the report
   says so.
4. Candidate set - if the labels in the data differ from the candidates a request
   supplies, the model is being asked a different question at inference.
