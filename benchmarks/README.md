# Task definitions (SPECS.md §40)

One directory per benchmark family, one `task.json` per task:

```
benchmarks/
├── public/              licensed public suites, zero-shot
├── enterprise/          customer-shaped decision tasks, supervised
├── streaming/           conversation-shaped decisions
├── knowledge_editing/   compiled knowledge with cited evidence
└── hardware/            latency, memory and cost on named hardware
```

A task file says **what** is measured and **what it is waiting for**. It never
contains a result: results live in reports written by `jev-bench run`, and the
leaderboard combines those. Mixing the two is how a tasks directory fills up with
numbers nobody can reproduce.

```console
$ jev-bench tasks --directory benchmarks
5 tasks across 5 families: 0 runnable, 5 blocked or template
```

Every task today is `blocked` or a `template`, and each one names its blocker. The
public suite registry (§6.1) has no verified suite: no licence review, no pinned
revision, no reviewed transformation. A repository that shipped a runnable task
pointing at whatever the model hub serves today would be publishing a moving
target as a benchmark.

`status` has three values:

| Status | Meaning |
| ------ | ------- |
| `ready` | runnable now: its suites are verified and its measures exist |
| `template` | a task shape for a customer's own data; no data ships here |
| `blocked` | waiting on a named artefact, and says which |

A `ready` task may not name a suite the registry still blocks, and a `blocked`
task must say what it is waiting for. `jev_bench.datasets.tasks` enforces both,
because two places disagreeing about whether a benchmark can run is worse than
either place on its own.
