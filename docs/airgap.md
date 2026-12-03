# Air-gapped installation

A bundle is a directory you can carry on a disk. It contains the software, the
model, the documentation and the hashes that prove nothing changed on the way.

## On the connected machine

```bash
# 1. train and export a model
jevkit quickstart --data claims.csv --directory claims --offline
# or, for an existing project:
jevkit export --output ./dist

# 2. build the wheelhouse from a clean environment (optional; the runtime is
#    standard library only, so wheels are only needed for a pip installation)
pip download --no-deps -d wheelhouse/ jevkit-contracts jevkit-bench jevkit

# 3. assemble the bundle
python3 scripts/build_offline_bundle.py bundles/jevkit-1.0 \
  --model claims/dist \
  --wheelhouse wheelhouse/ \
  --docs docs/ \
  --licences LICENSE \
  --development
```

`--development` is required while the model does not use a pinned UltraBERT
checkpoint. The builder refuses by default, because SPECS.md §27's release bundle
contains the *approved* checkpoint and this is not one:

```
error: this bundle would not contain the approved UltraBERT checkpoint
(encoder: reference-hashing), so it is a development bundle, not the SPECS.md §27
release bundle. Pass --development to build it with status 'development'.
```

The manifest's `status` then reads `development`, and the verification report
repeats it. A development bundle is complete and verifiable; it is not certified.

## On the air-gapped machine

```bash
# verify before trusting anything
python3 scripts/verify_artifacts.py bundles/jevkit-1.0

# install
./bundles/jevkit-1.0/install.sh
jevkit doctor
```

`install.sh` verifies every checksum, then installs from `wheels/` with
`--no-index`. If no sha256 tool is available it stops rather than installing files
it cannot check.

## What verification does and does not establish

| Question | Answered by |
| -------- | ----------- |
| Are these the files the manifest lists? | `checksums.sha256` + manifest hashes |
| Has any file changed since the bundle was built? | the same |
| Who built this bundle? | a detached signature in `signatures/` |
| Is the model any good? | nothing in the bundle; run `jevkit-bench` |

An unsigned bundle passes integrity and is labelled unsigned.
`verify_artifacts.py --require-signature` turns that into a failure (exit 2), so a
release pipeline cannot forget to sign. The signature itself is produced by your
PKI over `checksums.sha256` and copied in with `--signature`.

## Sections the manifest declares absent

SPECS.md §27 lists tokenizers and containers among the bundle contents. This
product's reference encoder is a hashed n-gram model with no tokenizer file, and
container images are published separately (§28). Rather than omit the sections,
the manifest names each one with the reason:

```json
"absent": {
  "tokenizers": "the reference hashing encoder tokenizes text in code and has no tokenizer file",
  "containers": "container images are published separately (§28); this bundle carries the runtime, wheels and model only",
  "signatures": "no detached signature was supplied. Hashes make the bundle tamper-evident; a signature makes it authentic"
}
```

An auditor reading that sees a decision. A directory with three missing folders
looks like an oversight.

## The installer never reaches the network

`install.sh` is generated, and generated so that it cannot:

* `pip install --no-index` - no package index is consulted even if one is
  reachable;
* `--find-links` points inside the bundle;
* no telemetry, no licence server, no model hub.

If a wheel is missing, `pip` fails. It does not fall back to the network, because
an installer that silently downloads is indistinguishable from one that was
compromised.

## Verifying on the target machine

```bash
python3 scripts/verify_artifacts.py /media/jevkit-offline-bundle --json
```

```json
{"ok": true, "status": "development", "signed": false, "files": 12,
 "components": {"models": 7, "documentation": 1, "licenses": 1,
                "model_verification": "ok", "sbom": "4 packages"},
 "problems": [], "warnings": ["unsigned: checksums detect alteration during transfer,
 not a substituted bundle", ...]}
```

The same verifier runs in the acceptance harness, so the release checklist's first
item is the same code an operator runs on arrival.
