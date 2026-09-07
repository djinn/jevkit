# jev-kit

*Your data. Your decisions. Your hardware.*

JEV Kit turns labelled enterprise data into a deployable decision engine on
commodity hardware, offline. It ships as one installable package with a CLI, a
local REST API, a Python SDK and an acceptance-test runner.

| Module          | Responsibility                                              |
| --------------- | ----------------------------------------------------------- |
| `backbone`      | encoder interface, reference encoder, UltraBERT verification |
| `decision_head` | question-conditioned candidate scoring                       |
| `training`      | import, inspect, split, train, resume, active learning       |
| `calibration`   | temperature scaling, abstention thresholds                   |
| `compiler`      | knowledge extraction, sparse tables, fusion, edit overlay    |
| `context`       | sliding windows, typed facts, corrections, session isolation |
| `calculations`  | deterministic dependency-tracked arithmetic                  |
| `policies`      | governance precedence and mandatory constraints              |
| `inference`     | engine, batching, structured responses                       |
| `export`        | model bundles, manifest hashing, verification                |
| `config`        | the `jev.yaml` project contract and training profiles         |
| `api`           | local REST API with typed errors and metrics                 |
| `cli`           | the `jev` command                                            |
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

`jev data import|inspect|split` uses the JEV Bench dataset tooling - the readers,
the leakage-safe splitter and the manifest builder live in `jev-bench` because
dataset governance is a benchmark concern (SPECS.md §40). Rather than maintain a
second splitter inside Kit, the CLI imports Bench lazily and tells you to install
it if it is missing (`pip install jev-kit[bench]`). Every other command needs
nothing beyond the standard library.
