# Benchmarking

`jev-bench` measures decision models without importing the product under test.

```bash
jev-bench adapters
jev-bench suites
jev-bench run --data claims.csv --model majority,tfidf-centroid --offline
jev-bench compare --baseline majority --candidate local-jev \
  --data claims.csv --json
```

## Adapters (JEV-007)

An adapter is anything that can answer "given these candidates, which one?".

| Spec | What it measures |
| ---- | ---------------- |
| `majority` | The accuracy floor: always predict the most frequent training label |
| `keyword` | The string-matching bar: token overlap between question and candidate |
| `tfidf-centroid` | A TF-IDF centroid classifier over hashed terms |
| `local-jev` / `http` | Any model speaking the SPECS.md §13 contract, over HTTP |
| `python:module:factory` | A third-party model, resolved explicitly |

The three baselines live inside Bench and share no code with the model under
test. A "beats baseline" number computed by the model's own scoring code is not a
benchmark.

Adapters are validated before scoring: one prediction per request, the label must
be a key in its own probability map, confidence in `[0, 1]`, and an abstention
must carry no label. A benchmark that silently accepts malformed output measures
the adapter's bugs, not the model.

```python
class MyAdapter:
    name = "my-model"
    version = "1.2.0"

    def describe(self) -> dict:
        return {"adapter": self.name, "version": self.version}

    def predict(self, requests):
        return [Prediction(label="FRAUD", confidence=0.91,
                           probabilities={"FRAUD": 0.91, "PAYMENTS": 0.09})
                for _ in requests]
```

`fit` is optional and takes the train split only.

## Suites

`jev-bench suites` lists the registered suites and their state. A suite that is
not verified is refused rather than replaced with something downloadable and
mislabelled:

```
$ jev-bench run --suite banking77 --model majority
error: suite 'banking77' is registered but not verified: licence review, revision
pinning and task transformation pending. Supply --data with a local copy in the
documented format instead.
```

Local data goes through `--data` (or `--train-data` for trainable adapters), and
the split hashes land in the report.

## Uncertainty

A single accuracy number is a point estimate. The runner:

* repeats the whole evaluation `--runs` times and reports the spread. A
  deterministic adapter produces identical repeats, and the report says so -
  "stdev 0" otherwise looks like a broken measurement;
* computes a **seeded percentile bootstrap** over per-example outcomes, so
  accuracy arrives with the interval the test set can support;
* compares two models by resampling **per-example differences** (paired), which
  removes the shared difficulty of each example.

```
Model          Macro-F1   95% interval       n
majority       0.3333     [0.208, 0.479]     60
tfidf-centroid 1.0000     [1.000, 1.000]     60
difference     +0.6667    [0.512, 0.821]     significant
```

Overlapping independent intervals are not evidence of no difference, and a point
estimate is not a superiority claim. The report's caveats repeat both.

## Reports

One result dictionary produces four files, so the HTML cannot disagree with the
CSV:

| Format | Contents |
| ------ | -------- |
| JSON | Everything, including per-example outcomes for reanalysis |
| CSV | One row per repeat |
| Markdown | The scorecard, per-class table, confusion matrix, latency, calibration, failure examples, reproducibility, caveats |
| HTML | One self-contained file, inline CSS, no scripts, no external assets |

The Markdown scorecard prints the SPECS.md §10 target and a verdict beside every
measurement, including rows the run cannot measure:

```
| Metric | Value | SPECS.md §10 target | Status |
| CPU P95 latency (ms) | 0.15 | <= 200 | MET |
| GPU P95 latency (ms) | not measured | <= 50 | not measured |
| External data transfer (bytes) | 0 | = 0 | MET |
```

A row that is omitted because the run could not measure it reads as if it was met.

## Offline runs

`jev-bench run --offline` installs the same socket guard the Kit CLI uses
(`jev_contracts.netguard`) and records the number of blocked attempts in the
report. "External data transfer: 0 bytes" is then a measurement rather than a
claim. Loopback stays open, because the point of the HTTP adapter is to measure a
local deployment.

## Energy and hardware

The hardware profile records platform, CPU count, RAM and timestamp. Energy per
decision is `null`: nothing measures it. A plausible figure in that field would be
the easiest lie in the report to believe.
