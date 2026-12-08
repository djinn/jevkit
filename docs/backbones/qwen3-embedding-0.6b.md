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

The probe is a linear map fitted with 60 full-batch epochs. Jevkit's head is a
question-conditioned candidate scorer trained with three to twenty epochs of
sparse AdaGrad, and asking whether *it* extracts the same signal is a different
question. It was run, and the answer at this scale is no:

| Head, trained on the same 1,500 examples | Accuracy | Macro-F1 | Coverage | P50 / P95 |
| ---------------------------------------- | -------- | -------- | -------- | --------- |
| reference hashing encoder | 0.6597 | 0.7057 | 0.804 | 12.2 / 14.9 ms |
| Qwen3-Embedding-0.6B features | 0.5506 | 0.6351 | 0.613 | 250 / 323 ms |

Scored on the same 770-example, label-stratified sample of the official test split
(`test.jsonl[::4]`, the file is grouped by label, so a prefix would have been 13
classes). Both heads used the same project recipe, 20 epochs with early stopping,
seed 42. Read the two caveats below before the table.

* **The training budget is 1,500 examples, not 9,503.** See "what the split costs"
  below. These numbers are not comparable to the 0.8315 / 0.8649 of the full
  hashing run and are not on the page as a replacement for it.
* **The head is not the probe.** On the requests it did answer, the Qwen3 head was
  *more* accurate than the hashing head (selective accuracy 0.898 at 61% coverage
  against 0.821 at 80%), and its calibration error was lower (ECE 0.102 against
  0.179). What it loses is coverage: the fitted abstention threshold, chosen on the
  500 validation examples, abstained on 39% of the test sample. A better-ranking
  model with a worse-calibrated reference point scores lower on accuracy that
  counts abstentions as wrong. That is a calibration finding, not a representation
  finding, and the honest summary is that the swap is *not yet* an improvement.

### What the split costs, measured

The earlier version of this section said the training path re-encodes 77 candidates
per example and that a pass would take ~16 hours. **That was wrong**, and the
correction matters more than the number: `jevkit.training.dataset.encode_examples`
encodes the whole label set once per call, so the repeated work is the *question*
half only. Measured on this machine, pinned Qwen3, 77 candidates, 1,024 dimensions:

| Quantity | Measured | 9,503-example projection |
| -------- | -------- | ------------------------ |
| encode + feature build | 173 ms per example (256-example sample) | ~27 min, once |
| one epoch of the head | ~50 s per 1,500 examples | ~5 min |
| resident memory of the encoded split | 9 MB/example at 256, 19 MB/example at 1,500 | 85–180 GB |

Each encoded example is 77 candidate vectors of 2,336 non-zero features - the
1024-dimension shared block, the 1024-dimension choice block hashed into 4,096
slots, and 24 x 12 hashed cross features - stored as tuples of Python ints and
floats. At ~19 MB per example a 9,503-example split does not fit in this machine's
62 GB, which is why the head above was trained on 1,500. **The blocker is the size
of the encoded representation, not the encoder pass**: a compact representation
(one shared block per example instead of one per candidate, array-backed indices
and values) is the next piece of work, and it is a prerequisite for any head number
on the full split.

What *was* fixed in the meantime is the inference half: `CandidateCache` (see
`docs/deployment.md`) memoises candidate vectors in the serving engine, so the
per-decision cost is one question encoding instead of one question plus 77
candidates. The 250 ms P50 above is that cache working; without it the same request
costs ~2.4 s, which is the number measured in the cost table earlier on this page.

## What is not verified

| Question | Status |
| -------- | ------ |
| Does a **Jevkit** head on these features beat the hashing encoder? | **Measured at 1,500 examples: no** (0.6351 vs 0.7057 Macro-F1). A linear probe on the full split does (0.8905 vs 0.8649). The full-split head run is blocked by the encoded split not fitting in 62 GB, not by the encoder |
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
