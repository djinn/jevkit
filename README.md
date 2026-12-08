# Jevkit Suite

Two independently shippable products for structured decision models.

* **Jevkit Bench** — *Measure decisions, not promises.* Vendor-neutral evaluation of
  structured decision quality, latency, memory, cost and reliability.
* **Jevkit** — *Your data. Your decisions. Your hardware.* Local training,
  knowledge compilation, stateful context, deterministic recalculation and a
  local inference API on commodity hardware.

The specification both products are built against is [`SPECS.md`](SPECS.md).

> **Naming.** The product is **Jevkit** - one word, no space. `SPECS.md` predates
> the rename and still uses the working name throughout, and the ticket numbers
> (`JEV-002`, `JEV-025`, ...) keep their original prefix because they identify rows
> of that document rather than anything user-facing. Everything you run, import or
> deploy says `jevkit`.

> **Interoperability.** `jevkit serve --systemone` speaks the SystemOne HTTP
> contract that TypeSafe's Jev and Cloudflare's Clef serve, so a client written for
> either can be pointed at a Jevkit deployment without changing. The wire format is
> compatible; the answers are the classifier in your bundle, and a question about
> labels it was never trained on is refused rather than answered with noise. See
> [deployment](docs/deployment.md#systemone-compatibility-jev-029).

> **Status: pre-alpha.** Nothing in this repository is certified. The 60-minute
> release promise, the UltraBERT backbone and the compiled-knowledge promotion
> criteria are targets, not measurements. See [`docs/status.md`](docs/status.md)
> for the current verification state and `SPECS.md §48` for the outstanding
> blockers.

Guides: [quickstart](docs/quickstart.md) · [hardware](docs/hardware.md) ·
[training](docs/training.md) · [deployment](docs/deployment.md) ·
[benchmarking](docs/benchmarking.md) ·
[Jev/Clef interoperability](docs/interop.md) · [air-gapped installation](docs/airgap.md)

## Layout

```
packages/
  jevkit-contracts/  shared decision, dataset and error contracts (no dependencies)
  jevkit-bench/      datasets, metrics, runners, adapters, reports, leaderboards
  jevkit/            backbone, decision head, training, calibration, export
                     (bundles, int8 weights), compiler, context, calculations,
                     policies, inference, api, monitoring, active learning, cli
benchmarks/        task definitions per family; results live in reports
tests/             unit, integration, security, regression, acceptance
containers/        cpu image; cuda and rocm refuse until JEV-030 030.8
scripts/           offline bundle builder, artifact verifier, container builder,
                   acceptance runner, stdlib lint
docs/              quickstart, hardware, training, deployment, benchmarking
```

## Quick start (developer)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
python3 -m pytest           # unit + integration + security + regression
make acceptance             # the 60-minute gate, long-running
```

Runtime code is standard library only; `pip install` of the three workspace
packages is enough to run the CLI, the API and the benchmark runner offline.

## Design constraints that shape the code

| Constraint | Consequence |
| ---------- | ----------- |
| Air-gapped operation (§27) | No import may touch the network; the offline bundle carries every artefact. |
| Deterministic responses (§13) | Responses are serialised by code, not by a language model. |
| Two independent products (§40) | Bench does not import Kit at runtime; Kit advertises an adapter only through `jevkit_contracts`. |
| One backbone (§2.1) | UltraBERT 150M only; a dependency-free reference encoder exists for development and CI. |
| Governance precedence (§31) | Mandatory policy > authoritative facts > calculations > neural score > abstention. |

## Offline distribution

```bash
python3 scripts/build_offline_bundle.py bundles/jevkit-1.0 \
  --model dist \
  --wheelhouse wheelhouse/ \
  --docs docs/ \
  --licences LICENSE \
  --development

python3 scripts/verify_artifacts.py bundles/jevkit-1.0
```

The bundle follows the SPECS.md §27 layout and verifies itself: `checksums.sha256`
covers every file except itself and `signatures/`, and `manifest.json` repeats the
per-file hashes, so a replaced file and a manifest rewritten to match it are both
caught. `install.sh` verifies the checksums and then installs from `wheels/` with
`--no-index`; with no checksum tool present it stops rather than install files it
cannot check.

Two things the bundle will not pretend:

* **A development bundle is not a release bundle.** §27 requires the *approved*
  model checkpoint. The UltraBERT pin exists (JEV-030) but its weights are a
  separate 760 MB download that this repository does not ship, so the builder
  refuses unless you pass `--development`, and the manifest status reads
  `development`.
* **Hashes are not a signature.** An unsigned bundle verifies its integrity and
  says it is unsigned; `--require-signature` turns that into a failure so a
  release pipeline cannot forget. The signature itself comes from the operator's
  PKI and is carried in `signatures/`.

Sections of the §27 layout that this product cannot fill - tokenizers for a hashed
n-gram encoder, container images published separately - are named in the manifest
under `absent` with the reason.

## Containers

`scripts/build_container.py` assembles the build context (the three source trees,
the entrypoint, a verified bundle's model and wheelhouse) and builds
`containers/cpu/Dockerfile` as `jevkit` or `jevkit-bench`. The image runs as uid 10001,
installs from that context with `--no-index` and needs no network at build time,
because the runtime has no third-party dependencies.

The `cuda` and `rocm` directories contain a README rather than a Dockerfile: the
images install nothing from PyPI, so the UltraBERT backbone cannot run inside one
yet, and no GPU runtime has been verified for it (JEV-030 030.8). An image with a
CUDA base that runs the CPU encoder would be a tag, not a capability. Apple MPS is not available in a Linux container and is not
claimed here.

## The release gate

```bash
make acceptance
# equivalently:
python3 scripts/run_acceptance.py --data claims.csv --bundle bundles/jevkit-1.0 \
  --critical-class CARD_FRAUD --output acceptance/
```

Twenty-two checks, one per line of the SPECS.md §36 checklist, run against a
project built from nothing: import, inspect, split, train, resume, calibrate,
evaluate, compile knowledge, serve, roll back, export. The report leads with the
honest count (`18 / 22`) and, for every line it could not certify, names the
artefact it is waiting for.

Four lines are blocked in this repository today, and the report says so rather
than measuring something adjacent and calling it certified:

| Check | Blocked on |
| ----- | ---------- |
| Pretrained baseline evaluated | a zero-shot runner over the pinned checkpoint (JEV-030) |
| Offline bundle signature verified | an operator signature (hashes alone verify, they do not authenticate) |
| Clean installation without network access | a wheelhouse in the bundle |
| Critical-class regression checks | a designated critical class; the harness refuses to invent one |

The default dataset is generated by the harness. It proves the pipeline runs end
to end; the report states plainly that it says nothing about model quality, and
that the §35 reference workload (BANKING77-derived, 500/200/500, three runs) has
not been executed.

The one public suite that has been run end to end is a local BANKING77 evaluation
at a pinned revision: 3,080 test examples, accuracy 0.8315 and Macro-F1 0.8649
from the reference hashing encoder, against a §10 target of 0.95. The numbers, the
data-licence notice and the list of what they do not establish are in
[docs/benchmarks/banking77.md](docs/benchmarks/banking77.md).

Swapping the encoder for a pinned semantic one (Qwen3-Embedding-0.6B, Apache-2.0)
was measured on the full split: 0.8737 Macro-F1 for the head on the hashing encoder
against 0.7049 on Qwen3 features, over the same 9,503 training examples and the same
3,080 test examples, a paired loss of 0.227 accuracy. It is not an improvement, and
77-candidate decisions through that encoder cost 311 ms P95 on CPU even with the new
candidate cache, against the 200 ms target. The features are better than the head is
at using them - a linear probe on the same frozen features reaches 0.8905 - and that
gap is written down rather than smoothed over.
