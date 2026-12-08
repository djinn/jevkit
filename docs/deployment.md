# Deployment

```bash
jevkit export --output ./dist
jevkit serve --model ./dist --host 127.0.0.1 --port 8080
```

The server is a single process, synchronous, loopback-bound by default. There is
no ASGI stack and no dependency beyond the standard library, because the deployment
target is a laptop in a room with no network.

## Configuration

| Setting | Default | Why |
| ------- | ------- | --- |
| `host` | `127.0.0.1` | Loopback unless an operator deliberately changes it |
| `port` | `8080` | `--port 0` binds any free port and reports it |
| `api_key` | `$JEVKIT_API_KEY` | Required for any non-loopback bind; minimum 16 characters |
| `max_body_bytes` | 262144 | Checked before the body is read |
| `max_batch_size` | 32 | Batches above this are refused, not truncated |
| `max_concurrent_requests` | 16 | Bounded semaphore; excess requests get a typed 429 |
| `max_sessions` | 1000 | Sessions beyond this are refused, not silently evicted |
| `sessions_path` | `:memory:` | A SQLite file survives restarts |
| `systemone` | off | Serves `POST /v1/systemone` and the SystemOne model list (JEV-029) |

Two refusals are worth knowing about, because both are deliberate:

* binding off loopback without a key is an error at construction, not a warning
  at startup;
* a bearer token shorter than 16 characters is refused - "hunter2" looks like
  protection and is worse than nothing.

The key is compared with `hmac.compare_digest` and never appears in `repr`, in
`describe()`, in `/v1/health`, in `/v1/metrics`, or in logs.

```bash
jevkit serve --check            # load the bundle, print config and routes, exit
```

## Routes (SPECS.md §22)

| Method | Path | Notes |
| ------ | ---- | ----- |
| POST | `/v1/decide` | One decision |
| POST | `/v1/decide/batch` | Up to `max_batch_size` |
| POST | `/v1/sessions` | Create a session |
| POST | `/v1/sessions/{id}/events` | Append text; facts and corrections are extracted |
| GET | `/v1/sessions/{id}/state` | Active facts, calculations, conflicts |
| DELETE | `/v1/sessions/{id}` | Release it |
| POST | `/v1/knowledge/update` | Activate a compiled knowledge version |
| GET | `/v1/models` | Model description and limitations; the SystemOne model list too when `--systemone` is on |
| POST | `/v1/systemone` | Only with `--systemone`; JEV-029 |
| GET | `/v1/health` | Unauthenticated liveness |
| GET | `/v1/metrics` | Prometheus text |

Anything else is a 404. An unsupported method on a real path is a 405 with an
`Allow` header, not `http.server`'s HTML 501.

## Candidate descriptions (JEV-031)

A request may explain what each candidate means:

```json
{"question": "Which department should handle this?",
 "context": "My card has been stolen.",
 "choices": ["FRAUD", "PAYMENTS"],
 "descriptions": {"FRAUD": "unauthorised transactions, stolen cards",
                  "PAYMENTS": "refunds, billing and card payments"}}
```

When a candidate has a description, that sentence - not the name - is what the
model scores. That is what makes a rename a non-event: two deployments that call
the same concept `PAYMENTS` and `BILLING` answer alike as long as the sentence is
the same. The field is optional, and a request without it behaves exactly as it did
before.

Constraints, all enforced at parse time and reported as `SCHEMA_VALIDATION_FAILED`:

* every key must be one of the offered `choices` - a description for a candidate
  that was not offered is refused rather than silently ignored, because ignoring
  it would let a caller believe a sentence shaped an answer it never reached;
* values are non-empty strings of at most 512 characters;
* a blank description is treated as absent, so the name is scored.

Two honest limits. A model trained without descriptions scores them badly, because
the candidate features it learned are the ones the names produced; descriptions are
worth using when the training corpus carries them (JEV-033). And a candidate whose
description is scored does not fall back to the name, so a nonsense description
produces a confident nonsense answer - the description is the specification of the
candidate, not a hint beside it.

## Errors

Every failure is a typed JSON body - schema violation, oversized body, bad token,
rate limit, internal error - because SPECS.md §10 requires 100% schema validity
including error responses. Unexpected exceptions are logged and reported
generically: an internal message can quote request content.

```json
{"error": {"code": "SCHEMA_VALIDATION_FAILED", "message": "request failed schema validation",
           "issues": [{"field": "choices", "message": "at least two candidates are required"}]},
 "schema_version": "1.0"}
```

## SystemOne compatibility (JEV-029)

TypeSafe's Jev and Cloudflare's Clef speak the same HTTP contract: post a `state`
and a map of named, typed `questions`, read a map of `answers` under the same
names. `jevkit serve --systemone` serves it, so a client written for either can be
pointed at a Jevkit deployment without its request or error handling changing.

```bash
jevkit serve --model ./dist --systemone --port 8080
```

It is opt-in for one reason: in this mode `GET /v1/models` also carries the
`models` list a Jev client reads (`name`, `description`, `release_date`), and a
deployment that never asked for compatibility should not answer that path with
someone else's document.

**What is compatible is the wire format.** What answers is the classifier in the
bundle - not Jev, not Clef - and the capability is the model's, so the rules are
enforced rather than papered over:

| Question | Answered when | Otherwise |
| -------- | ------------- | --------- |
| `choice` | the criteria are a subset of the labels the bundle was trained on | `422`, naming the labels it does have |
| `score` | same, with the ordered levels as labels | `422`, same list |
| `noul` | the deployment is binary on `yes`/`no` or `true`/`false` | `422`, naming the labels it does have |
| `box` | never | `400`: locating something in an image needs a vision model |
| `assets` | never | `400`: nothing here reads pixels |

A criterion the model has never seen would be scored as if it were noise, and a
`noul` on a three-way classifier cannot be a probability of yes at all - averaging
class probabilities would produce a number that looks calibrated and is not. So
both are refused with the contract's own `detail` body, which is what the client's
error handling already expects:

```json
{"detail": [{"loc": ["body", "questions", "tone", "criteria"],
             "msg": "this deployment was trained on no, yes; 'angry' is not among them, ...",
             "type": "value_error"}]}
```

The contract's request rules are applied to the letter: UTF-8 without a byte order
mark, JSON without `NaN` or `Infinity` (Python's `json` module accepts both; this
server does not), at most 64 levels of nesting in `state`, `instructions` and
`criteria`, and `400` for anything that breaks one of them. Validation failures are `422` with
one entry per offending field. `score` answers are the probability-weighted mean of
the level indices, which is what the contract calls an expected score.

The request's `model` is accepted whatever it says - a Jev client sends
`jev-latest`, and refusing that would break the one thing this mode exists for -
and the response reports the model that actually answered, which is the Jevkit
version from the bundle. `GET /v1/models` lists exactly that name.

Two things it does **not** do:

* `usage.input_tokens` is a word count of the `state` and the question
  instructions, and `output_tokens` is `0`. Nothing here tokenises for a model or
  bills for one; a client multiplying that by a price would be multiplying a guess.
  It is in the response because the field is required, and it is not labelled as
  billable.
* There is no long-context or image danger zone. `TypeSafe-Danger-Zone-Images` and
  `-Long-Context` are ignored, and the requests they gate are refused for the reason
  above rather than for the header.

What the same questions produce on a real Jev deployment and on a real Jevkit one
is measured in [`interop.md`](interop.md): identical request and answer documents,
and an accuracy difference that belongs to the models rather than to the protocol.

The mode refuses to start when the bundle does not record the labels it was trained
on (`decision_schema.json`) or its export date (`model_manifest.json`): every
question would then be refused for a reason the client cannot act on, which is
worse than not starting.

## Limits that prevent memory exhaustion

* `Content-Length` is checked before the body is read. An oversized request gets
  `413` and `Connection: close` and the body is **not** drained - reading ahead to
  be polite is exactly the memory exhaustion the limit exists to prevent.
* Chunked bodies are refused as an `INVALID_REQUEST` because they cannot be
  size-checked before reading; the client is told to send `Content-Length`.
* Concurrency is a bounded semaphore. When it is full the answer is a typed `429`
  rather than an unbounded queue of waiting requests.

## Candidate encoding cache

Scoring a decision encodes the question **and every candidate**. With the reference
hashing encoder that is cheap. With a neural backbone it is the whole cost: 77
candidates at ~81 ms each is ~2.4 s per decision on CPU, against ~82 ms once the
candidate vectors are in hand.

The candidates are the stable half of that work - a deployment scores the same
closed label set thousands of times - so both `jevkit serve` and the Python API memo
candidate encodings in a `CandidateCache`:

* **Bounded**, least-recently-used, 512 texts by default (~36 MB at 1,024
  dimensions). An unbounded dictionary keyed by request-supplied text is a memory
  leak with an attacker-friendly size knob.
* **Cannot change a decision.** It is a memo of a deterministic function keyed by
  the candidate text after description substitution, which is exactly the text the
  head was trained to score.
* **Per encoder instance.** A cache must not outlive its encoder, and must be
  cleared if the encoder's state changes (fitting IDF on the reference encoder
  changes every vector).
* **Hit and miss counters** are available on the object (`cache.stats()`), not in
  `/v1/metrics`: the metrics document is a contract with clients and this is a
  deployment detail.

Measured effect on the BANKING77 deployment with the pinned Qwen3 encoder: P50 250 ms
and P95 323 ms per decision with the cache, against ~2.4 s without it (one question
plus 77 candidates in a single forward). The remaining 250 ms is the question
encoding, which cannot be cached because the question is what varies.

## Sessions

A session accumulates typed facts with provenance, applies corrections by
authority, recalculates dependent values and reports conflicts. Sessions are
isolated: a fact in one session is invisible to another, and the acceptance
harness checks that with two sessions holding different facts.

`--sessions-path state.db` makes sessions survive a restart. The SQLite file is
the operator's to back up; nothing is written anywhere else.

## Knowledge

Serving compiled knowledge requires `knowledge.enabled: true` and a compiled
directory:

```bash
jevkit serve --model ./dist --knowledge-dir ./knowledge
```

The learned gate starts at zero scale, so compiled knowledge is cited as evidence
but changes no decision score until a gate is fitted:

```console
$ jevkit knowledge gate --experimental
Fitted the knowledge gate for version 1 on the validation split (200 examples)
  macro-F1: 0.8104 -> 0.8602   accuracy: 0.8300 -> 0.8750
  ESCALATE: scale 0.600
  gate file: ./knowledge/gate.json
```

Fitting is supervised, so it uses a held-out split - validation by default. The
search starts at all-zero and only accepts improvements, which means a fitted
gate cannot score worse than the model alone on the split it was fitted on; a
report showing every scale at zero is a statement about the table, not a failed
command. Scales are stored beside the versions and record the version they belong
to: per-label scales describe one association table, so a gate fitted for v1 is
not applied when v2 is active. `GET /v1/models` reports the gate state in
`limitations`.

## Drift (SPECS.md §33.1)

There is no decision log by default: nothing in this product records the questions a
deployment answers, because §32 says customer content is not logged. Drift is
therefore measured on a window the operator exports:

```console
$ jevkit monitor drift --current live-window.jsonl
Drift: 60 reference decisions (validation split) vs 40 current

| Signal | Reference | Current | Shift | Threshold | Status |
| ------ | --------- | ------- | ----- | --------- | ------ |
| class_distribution_js | 0.0000 | 0.4521 | +0.4521 | 0.1000 | MOVED |
| confidence_mean | 0.9421 | 0.9104 | -0.0317 | 0.0500 | within |
| abstention_rate | 0.0000 | 0.0000 | +0.0000 | 0.0500 | within |
| length_median | 38.0000 | 41.0000 | +3.0000 | 0.3000 | within |

Recommendation: investigate
  - the mix of predicted classes changed
```

The reference window is the validation split scored through the deployed model; the
current window is a JSONL file of requests, where `label` is optional. Without
labels the comparison covers distribution and behaviour only, and the report says
so rather than reporting accuracy as unchanged.

Two refusals matter:

* **A recommendation, not an action.** Retraining replaces a measured model with an
  unmeasured one until the release gate runs again, so the tool never does it.
* **No verdict on small samples.** Fewer than 30 decisions in either window returns
  `insufficient_evidence`: the numbers are reported and the recommendation is
  withheld, because a monitor that cries wolf on Monday is switched off by Friday.

Retraining is suggested only when two independent groups moved - quality plus
something else, or distribution plus behaviour. A confidence dip alone is usually a
harder slice of traffic; a class shift alone can be a marketing campaign.

The report holds counts, class shares and lengths, never the requests.
`artifacts/drift.json` is the artefact and `jevkit status` shows its verdict.

## Metrics (SPECS.md §32)

`/v1/metrics` is Prometheus text. Each `HELP` line says what the number is a
measurement of, because the useful question at 3am is "is this the thing I
think it is".

| Signal | Series | Notes |
|---|---|---|
| Request volume | `jevkit_http_requests_total{endpoint,status}` | endpoint is the route template, status a class (`2xx`, `5xx`), never the raw path |
| Error rate | `jevkit_http_errors_total{status}`, `jevkit_http_error_ratio` | the ratio is over the life of the process, not a window; there is no series before the first request |
| Latency distribution | `jevkit_http_request_duration_seconds_{bucket,sum,count,max}` | fixed buckets; no quantiles are invented from a summary |
| Abstention rate | `jevkit_abstentions_total`, `jevkit_abstention_ratio` | abstentions over decisions |
| Class distribution | `jevkit_decisions_by_class_total{class}` | classes are the model's own labels; `<abstained>` keeps the shares summing to 1 |
| Confidence drift | `jevkit_decision_confidence_mean`, `jevkit_decision_confidence_drift` | drift is the newest 32 decisions minus the 32 before; absent until both windows are full |
| Knowledge lookup failures | `jevkit_knowledge_lookups_total`, `jevkit_knowledge_lookup_failures_total` | a raising lookup also fails the decision, and both facts are recorded |
| Memory utilisation | `jevkit_process_resident_memory_bytes`, `jevkit_process_memory_total_bytes`, `jevkit_process_memory_utilization_ratio` | process RSS against host physical memory; not a cgroup limit, and the JSON snapshot says which source the number came from |
| Training progress | `jevkit_training_progress_ratio`, `jevkit_training_complete`, `jevkit_training_progress_age_seconds` | read from the progress file `jevkit train` writes beside its checkpoints; absent when this process was not told where training runs |
| Model-version distribution | `jevkit_model_version_total{version}` | version strings from the bundles that answered |

Rules the endpoint keeps:

* **A summary is not a distribution.** Latency is a sum, a count, a maximum and a
  bounded histogram of measured requests. `quantile="..."` never appears, because
  a fabricated p95 is worse than no p95.
* **Labels come from a fixed or model-defined set.** Nothing from the request
  becomes a label, so a client cannot create an unbounded series. Label values are
  escaped.
* **An unmeasured signal is absent, not zero.** A zero reads as "measured, nothing
  found"; a missing line reads as "this deployment does not produce that signal".
  Confidence drift before 64 decisions and training progress without a configured
  directory are therefore missing rather than `0`.
* **No request text.** Only counts, classes, lengths and latencies, per §32's
  "customer content must not be logged by default".

Training progress is written by `jevkit train` to `artifacts/checkpoints/progress.json`
(`jevkit-training-progress/1`) on every epoch, with a final line when the run returns.
`jevkit serve` points at `artifacts/checkpoints` when it exists; `--training-dir`
overrides it. The `age_seconds` gauge is how an operator distinguishes a run that
is still working from one that finished yesterday.

## Int8 export (JEV-025)

```console
$ jevkit export --output ./dist8 --quantize int8
Exported jevkit-1.0-20261130120000-int8 to ./dist8

Quantisation: int8-symmetric
  weight file: 8395 -> 5366 bytes (64% of the full-precision file)
  407 weights, scale 0.019026863701, max error 0.009448107548
  inference is not faster: this build has no int8 kernel
  decisions agree on 100.0% of 6 validation examples (accuracy +0.000)
```

Symmetric int8 (zero point 0) with one scale per tensor. The full-precision bundle
is written and verified first; quantisation is a second pass over a bundle that
already hashes, so the report can say the lossless artefact was sound before the
lossy step ran.

Three things it deliberately does not do:

* **it does not claim a speedup.** A sparse dot product over int8 weights is the
  same speed as one over floats unless the kernel is written for it, and there is
  no such kernel here. The report says `faster_inference: false` and the console
  output says so in words.
* **it does not assume decisions are unchanged.** It loads both bundles and
  decides every validation example with each, reporting the agreement rate and the
  accuracy delta. On separable synthetic data the rate is 1.0; on a real workload
  it is the number that decides whether the quantised artefact ships. The test
  split is not used - that number belongs to the release gate.
* **it does not keep the same version.** The model version gains `-int8`, because
  two artefacts of the same weights at different precisions are different
  artefacts and a leaderboard row that cannot say which one it measured cannot be
  compared. `/v1/models` reports the scheme and adds a limitation saying the
  weights are approximate.

Quantising an already-quantised bundle is refused: the error compounds and hides
inside a smaller file. An ONNX graph is JEV-025's other half and is not
implemented; `jevkit export --format onnx` still refuses with the ticket number rather
than writing a graph nobody here can execute.

## Shadow evaluation (SPECS.md §33)

```console
$ jevkit shadow --challenger ./dist8 --window window.jsonl
Shadow: jevkit-1.0-20261130120000 vs jevkit-1.0-20261130120000-int8
40 requests compared (0 skipped, 40 labelled)

Agreement: 100.0%   decisions changed: 0
Accuracy: champion 31/40, challenger 31/40 (+0.000)
Decisions won by the challenger: 0, lost: 0

Recommendation: investigate
  - the two models traded decisions without a clear winner on this window; ...
```

The champion is `./model` unless `--champion` names another bundle. Both models
answer every request in the window; nothing is served from the challenger and
nothing is promoted. That is what shadow means here - a measurement, not a traffic
split.

Four things the report deliberately does not do:

* **it does not report latency.** Both models run sequentially in one process, so a
  difference between their timings would measure the order of execution and the
  state of the caches. `jevkit evaluate` and the leaderboard measure latency, on named
  hardware.
* **it does not treat agreement as quality.** A window without labels gets
  agreement and class transitions; a challenger that changes every decision and is
  right more often looks identical to one that is wrong more often until a label
  says which. `accuracy_delta`, decisions won and decisions lost are reported when
  the window carries labels.
* **it does not recommend on a small window.** Below 30 labelled requests the
  recommendation is `insufficient_evidence`, the same floor the drift module uses.
  The counts are still printed.
* **it does not compare a bundle with a copy of itself.** Identical head weights,
  calibration and encoder are refused rather than reported as 100% agreement,
  which would be a fact about the copy.

The promotion rule is written down in `shadow_cmds._recommend`: a clean record
(challenger wins at least one, loses none, positive accuracy delta, 30+ labelled
requests) reads `consider_promotion`; a deficit reads `no_action`; a trade reads
`investigate`. Even `consider_promotion` is a suggestion - serving the challenger
is `jevkit serve --model ./dist8`, and rolling back is `jevkit serve --model ./dist`.

The report holds counts and transitions, never request text, and lands in
`artifacts/shadow.json`. `jevkit status` prints the last verdict with the two versions
it compared and how many requests it covered, because a recommendation without its
date and its versions is advice nobody can check.

## Offline proof

`jevkit serve --offline` installs the socket guard for the process lifetime: loopback
is allowed, everything else raises and is recorded. The container is still the
outer control - a process guard does not stop a C extension that opens a socket
without going through the `socket` module.
