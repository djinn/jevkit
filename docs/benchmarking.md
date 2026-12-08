# Benchmarking

`jevkit-bench` measures decision models without importing the product under test.

```bash
jevkit-bench adapters
jevkit-bench suites
jevkit-bench run --data claims.csv --model majority,tfidf-centroid --offline
jevkit-bench compare --data claims.csv --baseline majority \
  --model majority --model local-jev --json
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

`jevkit-bench suites` lists the registered suites and their state. A suite that is
not verified is refused rather than replaced with something downloadable and
mislabelled:

```
$ jevkit-bench run --suite banking77 --model majority
error: suite 'banking77' is registered but not verified: licence review, revision
pinning and task transformation pending. Supply --data with a local copy in the
documented format instead.
```

Local data goes through `--data` (or `--train-data` for trainable adapters), and
the split hashes land in the report.

`compare` takes `NAME[=ENDPOINT]` per model, and the label in the report is the
adapter name unless that name is already taken - then it is disambiguated by the
endpoint, so two deployments of the same adapter read as `local-jev` and
`local-jev@127.0.0.1:8104`. (Before that, the second one silently replaced the first
and the run failed with "a comparison needs at least two models", which is a confusing
way to be told you compared a model with itself.)

### A prefix is not a sample

`--max-examples` takes the first N rows in file order. On BANKING77's test split
that is a trap: the file is grouped by intent, so the first 500 rows contain 13 of
the 77 classes and the Macro-F1 of a run limited that way is meaningless (0.275 was
measured on one, against 0.70 on a stratified sample). Either score the whole file,
or cut a sample that spans the labels - `test.jsonl[::4]` for a grouped file - and
say in the report which sample it was. A report that does not say is not wrong so
much as unreadable.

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
| CSV | One row per repeat (per model per repeat in a comparison) |
| Markdown | The scorecard, per-class table, confusion matrix, latency, calibration, failure examples, data licence, reproducibility, caveats |
| HTML | One self-contained file, inline CSS, no scripts, no external assets |

`compare` produces a different report from `run`, because the numbers are
different: one row per model with its interval, its §10 verdict and the paired
difference against the baseline. The writer picks that shape from the result
itself, so a comparison can no longer be rendered as a single run that measured
nothing.

The Markdown scorecard prints the SPECS.md §10 target and a verdict beside every
measurement, including rows the run cannot measure:

```
| Metric | Value | SPECS.md §10 target | Status |
| CPU P95 latency (ms) | 0.15 | <= 200 | MET |
| GPU P95 latency (ms) | not measured | <= 50 | not measured |
| External data transfer (bytes) | 0 | = 0 | MET |
```

A row that is omitted because the run could not measure it reads as if it was met.

## Leaderboards and Pareto fronts (SPECS.md §10.1)

`jevkit-bench leaderboard` combines `report.json` files into one board per evaluation
mode. The five boards are separate because they answer different questions:

```
zero_shot             no task-specific training; candidates supplied at call time
supervised            fitted on a labelled training split of the same task
knowledge_augmented   compiled knowledge attached; evidence cited per decision
streaming             scored over a conversation, where earlier turns are context
hardware_efficiency   latency, memory and cost per decision on named hardware
```

```console
$ jevkit-bench leaderboard --report runs/jevkit.json --report runs/keyword.json=zero_shot
supervised: fitted on a labelled training split of the same task

| Model | Version | Macro-F1 | 95% interval | p95 ms | Repeats | Status |
| ----- | ------- | -------- | ------------ | ------ | ------- | ------ |
| jevkit | 1.0 | 0.9120 | 0.8871-0.9334 | 12.4 | 3 | official |

Pareto front (quality vs p95 latency): jevkit 1.0
```

Three properties matter more than the table:

* **No composite score.** Macro-F1, latency, memory and cost are reported side by
  side. A weighted index would hide the trade-off a buyer is trying to see.
* **Official and unofficial are labelled.** An entry needs at least two repeats, a
  recorded seed and a confidence interval to be official (§10.2). Anything less is
  listed with the reason instead of being dropped, because a board that hides weak
  evidence looks complete when it is not.
* **A front will not mix machines.** A Pareto front over latency, memory or cost
  refuses entries with different hardware signatures: p95 on a laptop and p95 on a
  server are measurements of two machines. Filter to one signature, or compare
  quality only - which is a property of the model, not of the box.

The front is computed with `quality` maximised and every other objective
minimised. Ties do not dominate, so two models that measure identically both appear:
a board that silently picks one is ranking its own tie-break rule.

## Multilingual tasks (JEV-023)

`benchmarks/multilingual/` holds what a language-coverage claim would have to be
measured against: MASSIVE intents zero-shot across eight languages, and a
cross-lingual-transfer template (train in one language, decide in another, report
the delta). Both are blocked or template, and the zero-shot one says why in the
blocker: the reference encoder hashes word n-grams and has never been evaluated on
any language but English, so the first number it produced would measure the
encoder's blind spot.

A `multilingual` task must name its `languages`; `jevkit-bench tasks` prints the union
so the coverage of the tree is visible without reading seven files.

## Task definitions

`benchmarks/` holds one `task.json` per family - public, enterprise, streaming,
knowledge editing, hardware - describing what is measured and what the family waits
for. `jevkit-bench tasks --directory benchmarks` lists them. No task is runnable
today: the five P0 public suites have a reviewed licence and a pinned revision but
no reviewed task transformation, so `jevkit-bench suites` refuses them and each
task file says what is missing.

The first public suite to be run end to end went through `--data` instead, with
a locally fetched copy: [`benchmarks/banking77.md`](benchmarks/banking77.md) records
that run, its numbers, its licence notice and what it does not establish.

## Offline runs

`jevkit-bench run --offline` installs the same socket guard the Kit CLI uses
(`jevkit_contracts.netguard`) and records the number of blocked attempts in the
report. "External data transfer: 0 bytes" is then a measurement rather than a
claim. Loopback stays open, because the point of the HTTP adapter is to measure a
local deployment.

## Data licence travels with the report

A benchmark report is a derived work. The numbers in it come from somebody else's
corpus, so the licence has to travel with them: a CSV pasted into a deck has no
footnote field, and a Markdown table copied into a ticket loses the comment above
it. Every format therefore carries the caveat itself.

| Where | What it says |
| ----- | ------------ |
| Markdown / HTML | A `## Data licence` section: status, SPDX identifier, redistribution verdict, source and pinned revision, and the attribution notice |
| CSV | `licence`, `licence_revision` and `redistribution` columns, repeated on every row |
| JSON | A `licence` object with the same fields plus the evidence URLs |
| Console | `jevkit-bench suites` prints the licence and revision per suite before any run exists |

The caveat is resolved, not assumed. `jevkit-bench` looks for a `jevkit-suite/1`
manifest beside the data file; failing that it uses the review register in
`jevkit_bench.datasets.licences`; failing that the run is labelled `unknown` with a
notice saying the operator supplied the file and this report makes no claim about
redistributing it. An unreviewed file is not guessed to be permissive, and a
corpus with per-source terms (MNLI) stays `restricted` even when an operator
overrides the fetch refusal with `--allow-restricted`.

Suites that carry share-alike terms get a different caveat: a published report or a
derived suite inherits that licence, so the report says so rather than letting the
reader assume the numbers are free to reuse.

## Energy and hardware

The hardware profile records platform, CPU count, RAM and timestamp. Energy per
decision is `null`: nothing measures it. A plausible figure in that field would be
the easiest lie in the report to believe.
