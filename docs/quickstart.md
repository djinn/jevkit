# Quickstart

From a labelled CSV to a served decision model, on one machine, without a network.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e packages/jev-contracts -e packages/jev-bench -e packages/jev-kit

jev doctor
jev quickstart --data claims.csv --directory claims
```

`jev doctor` prints what the machine can do and, where it cannot tell, says
`unknown` rather than guessing:

```
JEV Hardware Diagnostics

Platform: Linux x86_64
Python: 3.13.5
RAM: 66.6 GB
Accelerator: CPU
Accelerator detail: torch is not installed
Offline dependencies: Available (no third-party runtime dependencies)
Training profile: Quickstart
Recommended precision: FP32
Estimated memory: Pending workload analysis (jev train reports measured peak RSS)
Storage: 848.6 GB free at /home/ss/jevkit
Model artifacts: None (no exported model in this project)

Backbones:
  reference-hashing: available, not certified - development and CI stand-in; not UltraBERT
  ultrabert-150m: not available, not certified - No verified pin is registered. ...

Status: READY
```

`jev quickstart` runs nine steps and prints the SPECS.md §21.1 report. It is
orchestration: each step calls the same function the standalone command calls.

```
[1/9] hardware: READY (CPU)
[2/9] created project at claims
[3/9] imported 60 examples (3 labels)
[4/9] inspected: imbalance ratio 1.00, 0 conflicting questions
[5/9] split: train 42, validation 6, test 12
[6/9] baseline (majority class on validation): macro-F1 0.1667, accuracy 0.3333
      epoch 1: loss 0.2876, validation macro-F1 1.0000
      epoch 2: loss 0.0153, validation macro-F1 1.0000
      epoch 3: loss 0.0103, validation macro-F1 1.0000
[7/9] trained jev-1.0-20261130200550 (538 parameters, 0.0s)
[8/9] evaluation: validation macro-F1 1.0000, test macro-F1 1.0000
[9/9] exported and verified jev-1.0-20261130200550

# Training results

## Before training

# 16.7%

Macro-F1, majority-class baseline on validation (FRAUD, n=6)

## After training

# 100.0%

+83.3 percentage points on validation; 100.0% macro-F1 on the held-out test split
```

Read the report as follows.

* **Before training** is measured on your validation split - the most frequent
  training label applied to every validation example. It is not a quoted figure.
* **After training** is the model on the same split. A run that fails to beat the
  baseline still prints both numbers and lists what to look at: contradictory
  labels, class imbalance, dataset size.
* **What this report does not say** lists the caveats. With the reference encoder
  it says the numbers are not comparable to published JEV results; below 50
  training examples it says the dataset is under the quickstart profile's floor.

## The same journey by hand

```bash
jev init claims
jev data import claims.csv
jev data inspect
jev data split
jev train
jev evaluate --split test
jev export --output ./dist
jev serve --model ./dist --port 8080
```

Every command takes `--json` and prints the same numbers as its text output. Each
step is repeatable: `jev data split` records the seed and the split hashes, and
`jev train` replaces the model directory rather than merging into it.

## Asking it a question

```bash
curl -s localhost:8080/v1/decide -H 'Content-Type: application/json' -d '{
  "question": "my card payment was declined at the store",
  "choices": ["FRAUD", "PAYMENTS", "SUPPORT"]
}'
```

```json
{"abstained": false, "confidence": 1.0, "decision": "PAYMENTS",
 "model_version": "jev-1.0-20261130200550",
 "probabilities": {"FRAUD": 0.0, "PAYMENTS": 1.0, "SUPPORT": 0.0},
 "reason_codes": [], "schema_version": "1.0"}
```

The response is serialised by code, not generated: the same input produces the
same bytes, which is what makes a decision auditable.

## Where things live

```
claims/
├── jev.yaml                  project configuration (edit this, not the defaults)
├── data/raw/examples.jsonl   canonical imported examples
├── data/splits/*.jsonl       train / validation / test
├── data/dataset_manifest.json hashes, counts, split provenance
├── model/                    the trained bundle (verified on load)
├── artifacts/                training history, evaluation, quickstart report
├── knowledge/                compiled knowledge, when enabled
├── sessions/                 session state, when serving with persistence
└── dist/                     exported bundle for deployment
```

## Once it is serving

| Question | Command | Guide |
| -------- | ------- | ----- |
| Is the model still appropriate for the traffic? | `jev monitor drift --current window.jsonl` | [deployment](deployment.md#drift-specsmd-331) |
| Which examples should we label next? | `jev data review --pool pool.jsonl --count 50` | [training](training.md#what-to-label-next) |
| Can compiled knowledge move a decision? | `jev knowledge gate` | [deployment](deployment.md) |
| What is this deployment doing right now? | `GET /v1/metrics` | [deployment](deployment.md#metrics-specsmd-32) |
| Can the model ship smaller? | `jev export --quantize int8 --output ./dist8` | [deployment](deployment.md#int8-export-jev-025) |
| Is the new model better than the one serving? | `jev shadow --challenger ./dist2 --window window.jsonl` | [deployment](deployment.md#shadow-evaluation-specsmd-33) |
| Which model should we run? | `jev-bench leaderboard --report ...` | [benchmarking](benchmarking.md) |

Each of those answers a question the product can actually measure, and each says
what it cannot measure on this data.

## Troubleshooting

| Symptom | Cause | Fix |
| ------- | ----- | --- |
| `no jev.yaml in ...` | not inside a project | `jev init <name>` or `-C <project>` |
| `jev data ...` asks for `jev-bench` | Kit does not ship a second splitter | `pip install jev-bench` (or `pip install 'jev-kit[bench]'`) |
| `no model at ./model` | nothing trained yet | `jev train` before `jev serve` |
| `refusing to bind 0.0.0.0 without an API key` | off-loopback binding needs a token | `export JEV_API_KEY=...` (16+ characters) |
| Report says the model did not beat the baseline | more epochs will not help | add data, review contradictory labels, check the candidate set |
