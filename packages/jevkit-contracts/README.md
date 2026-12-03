# jevkit-contracts

Shared, dependency-free contracts used by both Jevkit Bench and Jevkit.

Two rules keep this package honest:

1. **No third-party imports.** Contracts are imported by the benchmark runner,
   the training harness, the REST API and the offline bundle verifier. Any
   dependency here becomes a dependency of every distribution.
2. **Deterministic serialisation.** Responses are serialised by code, never by
   a model. Key order, number formatting and rounding are fixed so that two
   runs of the same decision produce byte-identical JSON (see SPECS.md §13).

Contents:

| Module      | Responsibility                                        |
| ----------- | ----------------------------------------------------- |
| `decision`  | `DecisionRequest`, decision types, reason codes        |
| `response`  | `DecisionResponse` and the structured response contract |
| `errors`    | Typed error payloads and error codes                   |
| `records`   | Labelled decision examples used by bench and kit       |
| `manifest`  | Dataset manifests, splits and hashes                   |
| `validation`| Small validation helpers shared by all of the above    |
