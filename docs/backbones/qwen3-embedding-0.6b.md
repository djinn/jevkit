# Qwen3-Embedding-0.6B: the semantic starting point

This is the encoder Jevkit starts from when the reference hashing encoder is not
good enough. It is a **verified pin**, not a promotion: the bytes are pinned and
hash-checked, a zero-shot number exists, and a head fitted on its features has been
measured on a reduced training split (1,500 examples) but not yet on the full one.

Read the last table before quoting anything from this page.

## Why this one

`docs/backbones/candidates.md` lists fourteen permissive encoders. This one was
picked first for four reasons and one caveat:

| Reason | Evidence |
| ------ | -------- |
| It is trained for sentence similarity, not just masked language modelling | zero-shot BANKING77 Macro-F1 0.6679 against 0.1137 for the pinned UltraBERT-150M, same procedure, same data |
| Apache-2.0 | hub metadata and the model card agree |
| 1024 dimensions, 32K context | `config.json`: `hidden_size 1024`, `max_position_embeddings 32768` |
| It loads through `transformers` with no repository code | `model_type: qwen3` is native in 5.25.1 |
| **Caveat**: it is a decoder | `Qwen3ForCausalLM`; pooling is the last token, and it needs left padding |

## The artefact

| Field | Value |
| ----- | ----- |
| Repository | `Qwen/Qwen3-Embedding-0.6B` |
| Revision | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| Licence | Apache-2.0 |
| Parameters (measured) | 595,776,512 |
| Layers / hidden / heads | 28 / 1024 / 16 (8 KV heads, head_dim 128) |
| Intermediate size | 3072 |
| Vocabulary | 151,669, embeddings tied |
| Context | 32,768 tokens, RoPE theta 1e6 |
| Weights dtype | bfloat16 on the hub, materialised as float32 on CPU |
| Size on disk | 1,191,586,416 B (1.11 GiB) |
| Pooling | last token with left padding, then L2 normalisation |

### Per-file digests

| File | Bytes | sha256 |
| ---- | ----- | ------ |
| `model.safetensors` | 1,191,586,416 | `0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd` |
| `config.json` | 727 | `b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9` |
| `tokenizer.json` | 11,423,705 | `def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a` |
| `tokenizer_config.json` | 9,706 | `253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0` |

```console
$ jevkit backbone verify --checkpoint-dir ~/.cache/jevkit/qwen3-embedding-0.6b
qwen3-embedding-0.6b: Qwen/Qwen3-Embedding-0.6B@97b0c614be4d
  model.safetensors      ok             0437e45c9456 1,191,586,416 bytes
  config.json            ok             b5bf1f51fc45 727 bytes
  tokenizer.json         ok             def76fb08697 11,423,705 bytes
  tokenizer_config.json  ok             253153d0738c 9,706 bytes
verdict: this directory is the pinned artefact
```

`jevkit backbone verify` defaults to this backbone now, because it is the one this
project is moving to; pass `--backbone ultrabert-150m` to check the other pin.

## Measured, on this machine

12 CPUs, `torch` 2.15.0+cpu, `transformers` 5.25.1, float32, one run each.

| Measurement | Value |
| ----------- | ----- |
| Load (page cache warm, through `transformers`) | 1.27 s |
| Load through `load_backbone`, including hashing 1.2 GB | 3.16 s |
| Encode one short text | 116.6 ms median |
| Encode one question (batched alone) | 152 ms |
| Question + 77 candidates, one forward | 2,481 ms |
| **Question + 77 candidates, cached candidate vectors** | **82.5 ms median, 196.1 ms p95 per query** |
| Peak RSS (77-row batch) | 5,622 MB |
| Gradient flow | 310 / 310 tensors |
| Cosine, paraphrase pair | 0.8223 |
| Cosine, unrelated pair | 0.4291 |
| Same text alone vs batched | cosine 1.000000 (padding does not move the vector) |

The cached-candidate row is the one that matters: the candidate set is encoded once
per suite, so a 77-way decision costs one query encode. Without that cache the same
decision costs 2.5 s and the §10 latency target is unreachable — which is true of the
150M encoder too, and is a property of scoring candidates one by one, not of this
model.

## Zero-shot on BANKING77

No head, no training, no calibration: encode the candidate names once, encode each
customer message, take the nearest candidate by cosine. 3,080 untouched test
examples, 77 candidates (`docs/benchmarks/banking77.md`).

```console
$ python3 scripts/zero_shot_backbone.py --backbone qwen3-embedding-0.6b \
    --checkpoint ~/.cache/jevkit/qwen3-embedding-0.6b \
    --data data/suites/banking77/test.jsonl --label-style raw
```

| Encoder, zero-shot | Accuracy | Macro-F1 |
| ------------------ | -------- | -------- |
| Qwen3-Embedding-0.6B, label names as written (`card_arrival`) | **0.6737** | **0.6679** |
| Qwen3-Embedding-0.6B, labels as words (`card arrival`) | 0.6403 | 0.6228 |
| UltraBERT-150M, masked-mean pooling, same procedure | 0.1211 | 0.1137 |

The label-style row is not a curiosity: the model does better on `card_arrival`
than on `card arrival`, which is the opposite of what a tokeniser intuition
suggests, so both were measured instead of one being assumed. The UltraBERT row is
the control: a masked-LM representation without contrastive training ranks
candidates barely above chance, which is exactly why the choice of encoder matters
more than its parameter count here.

For scale, on the same split and the same 77 candidates:

| Setting | Accuracy | Macro-F1 |
| ------- | -------- | -------- |
| Qwen3-Embedding-0.6B, zero-shot | 0.6737 | 0.6679 |
| TF-IDF centroid, fitted on 9,503 examples | 0.7786 | 0.7777 |
| Jevkit head on the hashing encoder, fitted on 9,503 examples | 0.8315 | 0.8649 |
| Linear probe on frozen Qwen3 features, fitted on 9,503 examples | 0.8912 | 0.8905 |

So the starting point is a strong zero-shot encoder that a fitted TF-IDF centroid
still beats, and that a trained Jevkit head beats by 20 points. Once something is
fitted on top, the ranking flips — see the probe section below, and read its two
caveats before quoting it.

## Frozen-feature probe: does the representation carry more signal?

The question the zero-shot table cannot answer is whether these features beat the
hashing encoder's once something is fitted on both. The cheapest test is a linear
probe: the encoder stays frozen, a multinomial logistic regression is trained on the
9,503 examples, epochs are chosen on the same 500-example validation split, and the
result is scored on the same 3,080 test examples.

**This is not Jevkit's head.** It is a single linear layer on the query vector, with
no question-conditioned candidate scoring, no calibration and no abstention. It
answers "do these features separate the classes better", not "is this deployment
better".

| Model | Accuracy | Macro-F1 |
| ----- | -------- | -------- |
| Linear probe on frozen Qwen3-Embedding-0.6B features | **0.8912** | **0.8905** |
| Jevkit head on the reference hashing encoder, same split | 0.8315 | 0.8649 |
| Qwen3-Embedding-0.6B, zero-shot | 0.6737 | 0.6679 |

Sixty epochs of Adam, L2 1e-4, learning rate 0.01, batch = full train. Validation
Macro-F1 was 0.8559 at epoch 60 and still rising, so **0.8905 is a lower bound**: the
probe was stopped by a budget, not by convergence. The test number being above the
validation number is not a trick — the two splits are different samples of the same
distribution.

Two caveats that matter more than the digits:

* **Pretraining contamination is possible and unmeasurable here.** BANKING77 is built
  from real customer messages, and a model trained on web text may have seen them.
  The zero-shot row is the check: 0.6679 with no training at all is high enough to be
  worth distrusting, and the honest response is to report both numbers, not to pick
  the flattering one.
* **A probe is not a head.** Jevkit scores each candidate question-conditionally;
  a linear map from query to label does not. The comparison says which encoder
  deserves the training budget, nothing more.

### Does Jevkit's own head get the same result?

The probe is a linear map fitted with 60 full-batch epochs of Adam. Jevkit's head is
a question-conditioned candidate scorer trained with sparse AdaGrad, and asking
whether *it* extracts the same signal is a different question. It was run on the full
9,503-example split and the answer is no:

| Head, 9,503 training examples | Accuracy | Macro-F1 | Coverage | ECE | P50 / P95 |
| ----------------------------- | -------- | -------- | -------- | --- | --------- |
| reference hashing encoder | **0.8516** | **0.8737** | 92.1% | 0.076 | 11.9 / 15.7 ms |
| Qwen3-Embedding-0.6B features | 0.6247 | 0.7049 | 67.8% | 0.079 | 261 / 311 ms |

Scored on all 3,080 untouched test examples, same recipe for both (5 epochs, seed 42).
The paired difference in accuracy is +0.2269 for the hashing encoder, 95% interval
0.2088–0.2451, which is as unambiguous as this benchmark gets. Against the probe's
0.8905 Macro-F1 on the same frozen features, the head is leaving about 19 points on
the table - so the number below is a statement about the fitting procedure, not about
the encoder.

Three details that decide how to read it:

* **It had not converged.** Validation Macro-F1 0.658 → 0.700 → 0.731 → 0.744 → 0.737
  over five epochs, training loss 2.11 → 1.03 (the hashing head ends at 0.084).
  Five epochs at ~5.5 minutes each is what fit in the run, not what the model needs.
* **Its answered decisions are as good as the hashing head's.** Selective accuracy
  0.9210 against 0.9242, at 67.8% coverage against 92.1%. The abstention rule
  (threshold 1.0, target selective risk 0.05) is unsatisfied for both heads, and the
  Qwen3 head's narrower margins make it fire on a third of the suite.
* **It is 20 times slower.** 311 ms P95 with candidate caching; the remaining cost is
  one transformer forward pass per decision, which no cache can remove.

The reduced-budget run came first and is kept: 1,500 examples gave 0.6351 Macro-F1
(Qwen3) against 0.7057 (hashing) on a 770-example stratified sample, the same shape
of result at a tenth of the cost.

### Why the head caps at 0.70, and why more epochs will not move it

The head does not see the sentence. `CandidateFeatureSpace` builds its interaction
term from the **top 24 text components by magnitude**, and on a dense embedding those
24 components are not the sentence:

| Encoder | Non-zero components per text | Squared mass kept by the top 24 | by the top 12 |
| ------- | ---------------------------- | ------------------------------- | ------------- |
| reference hashing | 18 (median) | **1.000** - it keeps everything | 0.667 |
| Qwen3-Embedding-0.6B | 1,024 | **0.187** | 0.113 |

Worse, the block that *could* carry a text-only signal does nothing in
single-label training: with a softmax over candidates, the shared features add the
same value to every candidate, so their gradient sums to zero over the candidate set.
The trained head says exactly that - **0 of its 66,682 non-zero weights are in the
shared block**, all 1,024 choice weights are (a per-label prior, identical for every
example), and the remaining 65,658 are interactions built from those 24 components.
(The hashing head, same code, keeps 2,907 shared weights, which is consistent with
floating-point residue rather than signal.)

So the model ranks candidates using 18.7% of each embedding, selected by magnitude,
and no number of additional epochs can recover components that were never in the
feature vector. The linear probe sees all 1,024 dimensions, which is why it reaches
0.8905 with the same frozen features. **The gap between 0.7049 and 0.8905 is a
feature-construction gap, not a training-budget gap** - and it is the first thing to
fix, before any encoder is retrained.

### What the split costs, measured

Two wrong numbers were on this page before the run, and both are worth recording
because each one would have stopped the work for the wrong reason.

*The first*: "the training path re-encodes 77 candidates per example, ~16 hours per
epoch". It does not - `encode_examples` encodes the whole label set once per call
(`CandidateCache` now carries that across splits as well). Measured, on this machine,
pinned Qwen3, 77 candidates, 1,024 dimensions:

| Quantity | With tuples | With packed arrays |
| -------- | ----------- | ------------------ |
| encode + feature build | 173 ms per example | 154 ms per example |
| one epoch of the head | ~5 min per 9,503 examples | ~5 min per 9,503 examples |
| resident memory of the encoded split | 19 MB per example → ~180 GB | 1.6 MB per example → **15 GB measured** |

*The second*: "the full split does not fit in 62 GB, so 1,500 examples is the
budget". That was true of the representation, not of the problem. An encoded example
is 77 candidate vectors of 2,336 non-zero features, which as tuples of Python ints
and floats costs ~19 MB; the same pairs in `array('i')`/`array('f')` cost 1.6 MB,
because a float32 in an array is 4 bytes and a Python float is 24 plus a pointer. The
head now builds packed candidates by default, the full split encodes in ~40 minutes
and trains at 15–17 GB resident, and the run above is the result.

What did *not* get cheaper is the part that matters for serving: the encoder still
runs a 0.6B-parameter forward pass per decision, which is why the P95 above is 311 ms
with the candidate cache working and ~2.4 s without it.

## What is not verified

| Question | Status |
| -------- | ------ |
| Does a **Jevkit** head on these features beat the hashing encoder? | **No** - measured on the full split: 0.7049 against 0.8737 Macro-F1, a paired loss of 0.227 accuracy. The head had not converged (5 epochs) and a linear probe on the same frozen features reaches 0.8905, so this is a fitting result, not an encoder result |
| Any suite other than BANKING77 | **Not measured.** One suite, English, closed-label |
| The card's instruction prefix for queries | **Not measured.** The suggested instruction is a web-search retrieval prompt, not a decision prompt; using it, or a decision-specific one, is an experiment |
| MPS and CUDA | **Not verified.** CPU only, on the machine that wrote this |
| 32K context | **Not measured.** Every number here is at ≤256 tokens |
| bfloat16 inference on CPU | **Not measured.** The loader materialises float32; whether bf16 is faster here depends on the CPU |
| Quantised variants | **Not measured.** `jevkit export` quantises the head, not the backbone |
| Distribution | **Not done.** 1.2 GB of weights are a separate download; this repository ships the pin |

The loader, the pin and the gate are tested on every run; the weights are not in CI,
so a green build does not mean this page's numbers were re-measured.

## Using it

```yaml
# jevkit.yaml
model:
  backbone: qwen3-embedding-0.6b
  checkpoint: /path/to/verified/qwen3-embedding-0.6b
```

Training refuses to start until `jevkit backbone verify --checkpoint-dir` passes on
that directory, because a checkpoint whose bytes are not the pin is not the artefact
this page describes.
