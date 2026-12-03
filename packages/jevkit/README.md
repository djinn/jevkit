# jevkit

*Your data. Your decisions. Your hardware.*

Jevkit turns labelled enterprise data into a deployable decision engine on
commodity hardware, offline. It ships as one installable package with a CLI, a
local REST API, a Python SDK and an acceptance-test runner.

| Module          | Responsibility                                              |
| --------------- | ----------------------------------------------------------- |
| `backbone`      | encoder interface, reference encoder, UltraBERT verification |
| `decision_head` | question-conditioned candidate scoring                       |
| `training`      | import, inspect, split, train, resume                        |
| `active_learning` | ranking a pool of unlabelled requests for labelling        |
| `calibration`   | temperature scaling, abstention thresholds                   |
| `compiler`      | knowledge extraction, sparse tables, fusion, edit overlay    |
| `context`       | sliding windows, typed facts, corrections, session isolation |
| `calculations`  | deterministic dependency-tracked arithmetic                  |
| `policies`      | governance precedence and mandatory constraints              |
| `inference`     | engine, batching, structured responses                       |
| `export`        | model bundles, manifest hashing, verification, int8 weights  |
| `config`        | the `jevkit.yaml` project contract and training profiles         |
| `api`           | local REST API with typed errors and metrics                 |
| `monitoring`    | drift detection over decisions, never over request text       |
| `cli`           | the `jevkit` command                                            |
| `acceptance`    | the 60-minute release gate                                   |

## Why the core has no dependencies

The product promise is a laptop, 16 GB of RAM, no network and no ML expertise
(SPECS.md §1.1). Every dependency in the runtime is something an operator has to
carry into an air-gapped site, keep patched and audit. So the runtime, the API,
the calculations engine and the benchmark are standard library only; torch and
transformers appear only behind the `ultrabert` extra.

The reference encoder (`backbone/reference.py`) exists so that CI, the acceptance
harness and every unit test can run without a 150M-parameter checkpoint. It is
explicitly *not* UltraBERT, and every report that uses it says so.

## The one optional runtime dependency

`jevkit data import|inspect|split` uses the Jevkit Bench dataset tooling - the readers,
the leakage-safe splitter and the manifest builder live in `jevkit-bench` because
dataset governance is a benchmark concern (SPECS.md §40). Rather than maintain a
second splitter inside Kit, the CLI imports Bench lazily and tells you to install
it if it is missing (`pip install jevkit[bench]`). Every other command needs
nothing beyond the standard library.

## The guided journey

```bash
jevkit quickstart --data claims.csv --directory claims
```

Nine steps - doctor, init, import, inspect, split, baseline, train, evaluate,
export - followed by the report SPECS.md §21.1 asks for. It is orchestration, not
a second implementation: each step calls the same function `jevkit data`,
`jevkit train`, `jevkit evaluate` and `jevkit export` call, so a customer who later runs
one of those by hand gets the identical result. The journey stops at the first
step that cannot continue and says which one it was.

Two rules govern the report.

* **The baseline is measured.** "Before training" is the majority-class
  prediction on the validation split of *this* dataset, scored with the same
  metrics as the model. It is not a quoted figure.
* **A failed run still reports.** If the model does not beat that floor, the
  report prints both numbers and lists what to examine - contradictory labels,
  class imbalance, dataset size - instead of asking the customer to guess. A
  deployment collision at the last step is reported in the report, not raised as
  an error that discards nine successful steps.

`--json` prints the same report as a dictionary, and `artifacts/quickstart.json`
keeps it beside the model. `--deploy` starts the local API when training is done;
`--serve-seconds N` serves for N seconds instead of until interrupted, which is
what the acceptance harness uses.

## Knowledge, when it is earned

```bash
jevkit knowledge compile --source ./policies --experimental
jevkit knowledge status
jevkit knowledge diff
jevkit knowledge update --file policy-update.json
jevkit knowledge rollback --version 1
```

The compiler is experimental: SPECS.md §17.2 sets promotion criteria it has not
met, so `knowledge.enabled` is `false` in `jevkit.yaml` and every command above
refuses to run without `knowledge.enabled: true` (which itself requires
`experimental: true`) or a one-off `--experimental`.

Compilation reads a directory of `.txt`/`.md` documents and writes a versioned
artifact under `knowledge/versions/vN`: typed facts with the file, span and
pattern that produced each one, mined terminology, and - when labelled data is
available - a sparse class-association table. Association tables are built only
from splits the dataset manifest marks knowledge-eligible; the manifest contract
refuses to mark a test split eligible, so evaluation data cannot reach an artifact.

An update takes documents, not facts. `policy-update.json` lists the revised
sources; the facts of a replaced document are dropped before the new ones are
merged, because a sentence that no longer exists in the source must not keep
answering questions. `jevkit knowledge diff` reports every added, removed and changed
fact with its source, which is the review an insurer needs before activating v2.

Rollback activates an earlier published version without deleting anything:
versions are immutable, so "roll back" means "point serving at v1", not "undo".

The learned gate starts at zero scale, so a compiled artifact is cited as evidence
but changes no decision score until `jevkit knowledge gate` fits per-label scales on
a held-out split. The search starts at all-zero and only accepts improvements, so
the fitted gate cannot score worse than the model alone on that split; every scale
staying at zero is a finding about the table, and the report says so. Scales live
beside the versions rather than inside one, and record which version they belong
to - a gate fitted for v1 is not applied when v2 is active. Every command's report
repeats what state the gate is in rather than leaving the operator to discover it.
