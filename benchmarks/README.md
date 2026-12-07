# Task definitions (SPECS.md §40)

One directory per benchmark family, one `task.json` per task:

```
benchmarks/
├── public/              licensed public suites, zero-shot
├── enterprise/          customer-shaped decision tasks, supervised
├── streaming/           conversation-shaped decisions
├── knowledge_editing/   compiled knowledge with cited evidence
├── multilingual/        decisions in more than one language
└── hardware/            latency, memory and cost on named hardware
```

A task file says **what** is measured and **what it is waiting for**. It never
contains a result: results live in reports written by `jevkit-bench run`, and the
leaderboard combines those. Mixing the two is how a tasks directory fills up with
numbers nobody can reproduce.

```console
$ jevkit-bench tasks --directory benchmarks
7 tasks across 6 families: 0 runnable, 7 blocked or template
```

Every task today is `blocked` or a `template`, and each one names its blocker. The
public suite registry (§6.1) has no *verified* suite: all five P0 suites have a
completed licence review and a pinned revision ([docs/licences.md](../docs/licences.md)),
but no reviewed task transformation exists yet, so none is runnable. A repository
that shipped a runnable task pointing at whatever the model hub serves today would
be publishing a moving target as a benchmark.

`status` has three values:

| Status | Meaning |
| ------ | ------- |
| `ready` | runnable now: its suites are verified and its measures exist |
| `template` | a task shape for a customer's own data; no data ships here |
| `blocked` | waiting on a named artefact, and says which |

A `multilingual` task must list the `languages` it covers, because a per-language
accuracy whose language is unknown cannot be read. Tags are BCP-47-shaped
(`en`, `de`, `zh-Hans`); the loader checks the shape and nothing else, because
registering a subtag properly belongs to whoever imports the data.

A `ready` task may not name a suite the registry still blocks, and a `blocked`
task must say what it is waiting for. `jevkit_bench.datasets.tasks` enforces both,
because two places disagreeing about whether a benchmark can run is worse than
either place on its own.
