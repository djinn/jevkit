# Interoperability: Jev and Jevkit on the same questions (JEV-029)

`jevkit serve --systemone` implements the wire contract TypeSafe's Jev and
Cloudflare's Clef serve. This page records what happened when the same 21
questions were sent to Jev and to a Jevkit deployment, because "compatible" is a
claim about a format and this is the measurement that says which parts of the
claim are true.

Measured 2026-12-04 with:

| | Jev | Jevkit |
| --- | --- | --- |
| Model | `typesafe/jev-1.14-20261014` | `jevkit-1.0-20261203233604` |
| Reached through | OpenRouter `POST /api/alpha/decisions` | `POST /v1/systemone` on loopback |
| Encoder | not published | reference hashing encoder, not UltraBERT |
| Training | none supplied; zero-shot on this task | 56 examples, 3 labels, 4 epochs (stopped early) |
| Tool | `jevkit-bench run --model jev` | `jevkit-bench run --model systemone` |

Both received byte-identical request documents: one `choice` question named
`decision`, instructions "Which label best describes this text?", criteria
`FRAUD`, `PAYMENTS`, `GENERAL_SUPPORT`, and the message as `state`.

## The result

| Metric | Jev | Jevkit |
| --- | --- | --- |
| Accuracy (21 held-out examples) | **0.952** (20/21) | **0.524** (11/21) |
| 95% bootstrap interval | 0.881 – 1.000 | 0.381 – 0.667 |
| Macro-F1 | 0.952 | 0.429 |
| Expected calibration error | 0.079 | 0.445 |
| Mean reported confidence | 0.893 | 0.984 |
| Latency p50 / p95 | 468 ms / 1169 ms | 1.19 ms / 1.60 ms |
| Cost per 1,000 decisions | about $0.057 | not reported (local; joules are not invented here) |

Agreement on the 21 examples: **12 / 21 (57%)**.

| | Count |
| --- | --- |
| Both right | 11 |
| Jevkit right, Jev wrong | 0 |
| Jev right, Jevkit wrong | 9 |
| Both wrong | 1 |

## What this does and does not show

**It shows the format is interchangeable.** The same request document worked
against both endpoints, the answers came back in the same shape with the same
field names, and both ran through the same benchmark adapter and metrics without
a per-model code path. That is what JEV-029 set out to do.

**It does not show Jevkit is comparable in quality, and nothing here is a claim
that it is.** Three things are being measured at once and only the first is about
the protocol:

* **Different kinds of model.** Jev is a hosted system-one model that answers
  arbitrary questions about arbitrary text with no training. The Jevkit
  deployment here is a linear head over a word-hashing encoder fitted on 56
  sentences. The reference encoder exists so the pipeline can be tested without a
  certified backbone; SPECS.md §2.1's UltraBERT is blocked on an empty checkpoint
  pin (JEV-030), which is pinned and verified but whose weights this machine
  downloaded once and this repository does not ship. A number produced by the
  reference encoder is not the
  product's ceiling and the reports say so.
* **The failure is a class collapse, not noise.** Jevkit predicted
  `GENERAL_SUPPORT` zero times in 21 examples, sending 14 to `PAYMENTS`. On
  out-of-distribution phrasing a linear model over hashed n-grams falls back on
  the vocabulary it memorised, and with 56 training examples it memorised most of
  it (training loss fell to 0.015 by the second epoch).
* **The confidence is worse than the accuracy.** Jevkit's mean confidence was
  0.984 while it was right 52% of the time; its ECE of 0.445 says the number
  attached to a wrong answer is as large as the one attached to a right answer.
  Jev's ECE of 0.079 is what calibrated means. A deployment that routes on a 0.9
  threshold would send nine wrong answers to a person who trusts the number.

Two things are *not* comparable at all and should not be read across:

* **Latency.** 1.19 ms is a loopback call to a 4,640-parameter head; 468 ms is a
  network round trip to a hosted model through a router. Different machines,
  different amounts of work, and SPECS.md §10.1 requires a named hardware
  signature for any latency claim.
* **Cost.** $0.057 per 1,000 decisions is OpenRouter's recorded price for
  Jev 1.14 on this task. Jevkit's cost is compute the operator already owns; the
  report prints `null` for joules per decision rather than estimating them.

And the sample is 21 examples, 7 per class, written by the same person who wrote
the training data (disjoint sentences, but not an independent source). The
intervals above are wide enough that the only defensible reading is directional:
with this much training data and this encoder, Jevkit is far behind. It says
nothing about what a Jevkit deployment trained on a few thousand labelled
examples with a certified backbone would do.

## The capability boundary, measured

The same five messages, asked the three question types the contract defines. Jev
answers all of them. Jevkit answers the one it was trained for and refuses the
rest with the contract's own error body:

| Question | Jev | Jevkit |
| --- | --- | --- |
| `choice` over `angry`/`calm`/`excited` (a sentiment task) | `{"type": "choice", "choice": "calm", "confidence": 0.52, ...}` | `422`, "this deployment was trained on FRAUD, GENERAL_SUPPORT, PAYMENTS; 'angry', 'calm', 'excited' are not among them" |
| `noul`, "Is this message urgent?" | `{"type": "noul", "noul": 0.85}` | `422`, "a noul question asks for the probability of yes, which needs a binary deployment trained on yes/no" |
| `score`, urgency on three levels | `{"type": "score", "score": 1.97, "legend": {...}, ...}` | `422`, the same label refusal |
| `choice` over the three trained labels | `PAYMENTS`, probabilities `{FRAUD: 0, PAYMENTS: 0.99, ...}` | `PAYMENTS`, probabilities `{FRAUD: 0.0, PAYMENTS: 1.0, ...}` |

This is the honest shape of "compatible": a client written for Jev can talk to
Jevkit, and it will be told - in the format it already parses - when a question
asks for something the model was never trained to answer. It will not be handed a
plausible number for a task the deployment cannot do.

## Reproducing it

```bash
# 1. the deployment under test
jevkit train --epochs 12
jevkit export --output ./dist
jevkit serve --model ./dist --systemone          # prints the URL

# 2. the same 21 questions to both
jevkit-bench run --model systemone --endpoint http://127.0.0.1:8080/v1/systemone \
  --remote-model jevkit --data heldout.jsonl --repeats 2

jevkit-bench run --model jev --endpoint https://openrouter.ai/api/alpha/decisions \
  --remote-model '~typesafe/jev-latest' --api-key "$OPENROUTER_API_KEY" \
  --data heldout.jsonl --repeats 2
```

`--remote-model` is the name sent as `model` in the SystemOne request. Jevkit
ignores it and answers with the version it is serving, so the response - not the
request - says which model produced a number. TypeSafe's own endpoint is
`https://api.typesafe.ai/v1/systemone` and needs a TypeSafe key; OpenRouter
proxies the same contract, which is how this was measured without one.

The benchmark adapter lives in Jevkit Bench rather than in Kit, because a
measurement that imports the model it is measuring cannot be trusted to measure a
competitor's endpoint - and because the same adapter then scores a Jevkit
deployment, Jev, Clef and a customer's own endpoint with one set of metrics.

Two practical notes on the adapter:

* it asks one question per HTTP call. The contract supports batching several
  questions into one request, but a batch mean is not any single request's
  latency, and one refused question would fail its neighbours;
* it sends criteria descriptions only when the caller supplies them. Jev reads
  them; Jevkit's implementation uses the criterion *name* and treats the
  description as context. The run above sent none, and a second run of the same
  21 examples with descriptions scored Jev the same 20/21.
