# JEV Suite

Two independently shippable products for structured decision models.

* **JEV Bench** — *Measure decisions, not promises.* Vendor-neutral evaluation of
  structured decision quality, latency, memory, cost and reliability.
* **JEV Kit** — *Your data. Your decisions. Your hardware.* Local training,
  knowledge compilation, stateful context, deterministic recalculation and a
  local inference API on commodity hardware.

The specification both products are built against is [`SPECS.md`](SPECS.md).

> **Status: pre-alpha.** Nothing in this repository is certified. The 60-minute
> release promise, the UltraBERT backbone and the compiled-knowledge promotion
> criteria are targets, not measurements. See `docs/status.md` for the current
> verification state and `SPECS.md §48` for the outstanding blockers.

## Layout

```
packages/
  jev-contracts/   shared decision, dataset and error contracts (no dependencies)
  jev-bench/       datasets, metrics, runners, adapters, reports, leaderboards
  jev-kit/         backbone, decision head, training, calibration, compiler,
                   context, calculations, policies, inference, api, cli
benchmarks/        task definitions and reference workloads
tests/             unit, integration, security, regression, acceptance
containers/        cpu / cuda / rocm images
scripts/           offline bundle builder, artifact verifier, acceptance runner
docs/              quickstart, hardware, training, deployment, benchmarking
```

## Quick start (developer)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest            # unit + integration + security + regression
make acceptance             # the 60-minute gate, long-running
```

Runtime code is standard library only; `pip install` of the three workspace
packages is enough to run the CLI, the API and the benchmark runner offline.

## Design constraints that shape the code

| Constraint | Consequence |
| ---------- | ----------- |
| Air-gapped operation (§27) | No import may touch the network; the offline bundle carries every artefact. |
| Deterministic responses (§13) | Responses are serialised by code, not by a language model. |
| Two independent products (§40) | Bench does not import Kit at runtime; Kit advertises an adapter only through `jev_contracts`. |
| One backbone (§2.1) | UltraBERT 150M only; a dependency-free reference encoder exists for development and CI. |
| Governance precedence (§31) | Mandatory policy > authoritative facts > calculations > neural score > abstention. |
