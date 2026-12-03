# jevkit-bench

*Measure decisions, not promises.*

Vendor-neutral evaluation of structured decision models: local encoder heads,
generative models behind an adapter, decision APIs, rules engines and hybrids.

Jevkit Bench does **not** import Jevkit. A Kit deployment is evaluated through the
same adapter contract as a remote API, so an organisation that never installs
Kit can still use the benchmark, and a Kit score cannot be inflated by a
private back channel.

| Module      | Responsibility                                                    |
| ----------- | ----------------------------------------------------------------- |
| `datasets`  | loading, manifest building, leakage-safe splitting, suite registry |
| `metrics`   | decision quality, calibration, selective risk, operational cost    |
| `runners`   | execution, repeats, paired bootstrap intervals                    |
| `adapters`  | model contract; local, rules, classical and remote implementations |
| `reports`   | JSON, CSV, Markdown and self-contained HTML                       |
| `leaderboard` | per-mode boards and Pareto fronts                               |
