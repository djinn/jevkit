# Bigger backbones: what to try next, and what it costs

`docs/backbones/ultrabert-150m.md` pins and verifies the 150M checkpoint. This page
answers the next question: if the decision head deserves a stronger encoder, which
checkpoints are actually available, under which licence, at what cost — and what
would have to be measured before one of them replaces the pin.

Nothing here is a recommendation to switch. A backbone substitution is a decision
with evidence behind it, and the only evidence that counts is a measured
improvement on a frozen suite.

**Chosen as the starting point: Qwen3-Embedding-0.6B.** It is pinned, verified and
measured zero-shot — 0.6679 Macro-F1 on BANKING77 with no training, against 0.1137
for the pinned UltraBERT-150M under the same procedure. The evidence, including what
it does not prove, is in [`qwen3-embedding-0.6b.md`](qwen3-embedding-0.6b.md).

## Three different things people mean by "trained better"

| Lever | What it buys | What it costs | Where it lives |
| ----- | ------------ | ------------- | -------------- |
| More parameters | A richer representation, if the head was capacity-limited | Latency × candidate count, RAM, download size | this page |
| Better pretraining objective | Candidate similarity that already means something, instead of a generic masked-LM representation | Nothing at inference; a different tokenizer and pooling convention | this page, "sentence-embedding" rows |
| More or better training data | Usually the largest single gain, and the one the current run is starved of (9,503 examples) | Authoring, licensing, contamination risk | JEV-033, not a checkpoint |

The BANKING77 run is a case in point: 963,991 head parameters on a hashing encoder
reached 0.8649 Macro-F1, and the head was not obviously the bottleneck — 2 epochs on
9,503 examples was. A 2.5× bigger encoder trained on the same 9,503 examples may
buy very little. That is a hypothesis to test, not a plan.

## Measured cost on this machine

Same script, same prompts, `transformers` 5.25.1, `torch` 2.15.0+cpu, 12 CPUs,
float32, one run each. The encoder maths is the masked-mean pooling in
`UltraBertEncoder._encode_one`; the models were loaded through `transformers`
directly because the Jevkit loader refuses a backbone with no pin, by design.

| | UltraBERT-150M (pinned) | UltraBERT-380M |
| --- | --- | --- |
| Parameters (measured) | 151,032,576 | 377,537,536 |
| Hidden / layers / heads | 768 / 24 / 6 | 1024 / 24 / 8 |
| Intermediate size | 1024 | 3072 |
| Native context | 32,768 tokens | 32,768 tokens |
| Weights on disk | 759,869,312 B (725 MB) | 1,719,891,376 B (1.64 GB) |
| Load from page cache | 0.98 s | 0.96 s |
| Encode one short text (median of 15) | 64.7 ms | 83.9 ms |
| Encode one question, batched | 36 ms | 89 ms |
| Question + 77 candidates, one forward | **694 ms** | **1541 ms** |
| Peak RSS | 1,711 MB | 3,514 MB |
| Gradient flow | 218 / 218 tensors | 218 / 218 tensors |
| Cosine, paraphrase pair | 0.8512 | 0.9190 |
| Cosine, unrelated pair | 0.6460 | 0.7584 |

Two things in that table matter more than the size ratio.

**Scoring 77 candidates in one request costs ~0.7 s (150M) to ~1.5 s (380M)**, which
is 3.5× to 7.7× the §10 CPU P95 target of 200 ms. The candidate set has to be
embedded per request because the contract allows arbitrary candidates. A deployment
with a fixed taxonomy can cache the candidate vectors and pay only the question
(36 / 89 ms), which fits the budget comfortably — that caching path does not exist
in Jevkit yet, and without it *even the pinned 150M* misses the latency target on a
77-way decision. This is the real constraint on "bigger", not the parameter count.

**RAM grows with the model, not with the sequence**: 3.5 GB peak for the 380M in
float32, on a box whose quickstart profile promises 16 GB. An int8-quantised 380M
would fit in roughly the 150M's footprint, but the repository's quantisation path is
documented as a size/error measurement, not a speedup.

The two cosines are three hand-written sentences, not a quality measurement. They
say the 380M separates a paraphrase from an unrelated sentence by a larger margin in
absolute terms; they do not say it classifies better.

## Same family, next size up: UltraBERT-380M

`dmis-lab/UltraBERT-380M` at revision `671a38c087233c0cc72c5bfceea6fffa2822f1db`,
Apache-2.0, is the least disruptive option in the table below, and the only one this
page has actually loaded:

* same tokenizer — `tokenizer.json` and `tokenizer_config.json` have byte-identical
  digests to the pinned 150M (`38734bb1…`, `3a612a73…`), so candidate strings
  tokenise exactly as they do today;
* same architecture — `model_type: ultrabert`, RoPE with alternating 128/128/null
  attention windows, RMSNorm 1e-6, SiLU, 49152-token vocab;
* the only differences the loader sees are `hidden_size` 1024 instead of 768 and a
  wider MLP, so `UltraBertEncoder.dim` and the decision head follow the config.

The checkpoint also ships `head_50%.pth` and a classifier head inside the
`safetensors` file (`cls.weight`, `head.linear1/2.weight`), which `AutoModel` reports
as unexpected and drops. That is expected for a masked-LM artefact, and it is why the
pinned digests cover the file, not the parameters that happen to be loaded.

Per-file digests, for the pin that a decision would create:

| File | Bytes | sha256 |
| ---- | ----- | ------ |
| `model.safetensors` | 1,719,891,376 | `5bd92c9d80e023efab4ea6f476dfde5042d6f0a2c7a26fa868c783f68db52186` |
| `config.json` | 1,720 | `a6fb19b7bdd7f991c7208214693b2f6edde921c147cae14037cfc90413a6e044` |
| `tokenizer.json` | 3,523,470 | `38734bb17ef19f84c67b5eb5692bea19801ffd02cb5c5ffc11429e76b0242e08` |
| `tokenizer_config.json` | 765 | `3a612a73deb56eb875a917534a2436ee1934e0c6b9458e28b326cb3bfb4661a9` |

Adding it to `jevkit.backbone.verification.PINNED_CHECKPOINTS` is a four-field entry
plus a name the loader accepts; it is deliberately not done here, because a pin is a
claim that this repository ships and supports a checkpoint, and nobody has decided
that yet. It is also **not** verified on MPS or CUDA, and there is no quality number
for it — the pinned 150M does not have one either.

Also in the family: `UltraBERT-Embed-150M` (`b06b3672…`), the same 150M encoder
packaged as a sentence-transformers model with a pooling module. Same size, different
training objective — interesting if the head turns out to want a similarity-tuned
space, not interesting if the goal is capacity.

## The shortlist, verified against the hub

Metadata read from the Hugging Face API and each repository's `config.json` on
2026-12-08. `params` is the hub's `safetensors` total where it exists (DeBERTa v3
publishes none — those rows are marked). "Native" means `transformers` 5.25.1 has
the architecture, so no `trust_remote_code` and no arbitrary code in the load path.

### Sentence-embedding encoders (already trained for pair similarity)

| Checkpoint | Params | Licence | Context | Native | Note |
| ---------- | ------ | ------- | ------- | ------ | ---- |
| `lightonai/modernbert-embed-large` | 394,781,696 | Apache-2.0 | 8,192 | yes | ModernBERT-large trained for sentence similarity (MTEB results in the repo); 1024 dims |
| `Alibaba-NLP/gte-large-en-v1.5` | 434,139,136 | Apache-2.0 | 8,192 | yes | strong English retrieval baseline; 1024 dims |
| `Alibaba-NLP/gte-multilingual-base` | 305,369,089 | Apache-2.0 | 8,192 | yes | 768 dims, multilingual, small |
| `Snowflake/snowflake-arctic-embed-m-v2.0` | 305,368,320 | Apache-2.0 | 8,192 | yes | GTE architecture, 768 dims |
| `BAAI/bge-large-en-v1.5` | 335,142,400 | MIT | 512 | yes | the widely-copied English baseline; 1024 dims |
| `intfloat/e5-large-v2` | 335,142,400 | MIT | 512 | yes | needs the `query:` / `passage:` prefixes to work as trained |
| `mixedbread-ai/mxbai-embed-large-v1` | 335,141,888 | Apache-2.0 | 512 | yes | BERT-large lineage, 1024 dims |
| `Snowflake/snowflake-arctic-embed-l-v2.0` | 567,754,752 | Apache-2.0 | 8,194 | yes | 1024 dims, multilingual |
| `BAAI/bge-m3` | ≈568 M (no safetensors published) | MIT | 8,194 | yes | multilingual, multi-granularity; ships `pytorch_model.bin` only, see below |
| `microsoft/harrier-oss-v1-0.6b` | 596,049,920 | MIT | 32,768 | yes (decoder) | multilingual embedder, Qwen3 backbone, last-token pooling, 1024 dims |
| `microsoft/harrier-oss-v1-270m` | 268,098,176 | MIT | 32,768 | yes (decoder) | same family, 640 dims, cheap enough to try first |
| `intfloat/multilingual-e5-large` | 559,890,946 | MIT | 514 | yes | 24 layers, 1024 dims |
| `Qwen/Qwen3-Embedding-0.6B` | 595,776,512 | Apache-2.0 | 32,768 | yes (decoder) | **chosen and pinned**; last-token pooling, 1024 dims, zero-shot 0.6679 Macro-F1 on BANKING77 |

### Masked-LM bases (a generic representation; the head does the work)

| Checkpoint | Params | Licence | Context | Native | Note |
| ---------- | ------ | ------- | ------- | ------ | ---- |
| `answerdotai/ModernBERT-large` | 395,881,664 | Apache-2.0 | 8,192 | yes | 28 layers, 1024 dims; the modern BERT replacement |
| `microsoft/deberta-v3-large` | ≈435 M (config-derived) | MIT | 512 | yes | disentangled attention; ships `pytorch_model.bin` only |
| `FacebookAI/roberta-large` | 355,412,571 | MIT | 514 | yes | well understood, still competitive as a base |
| `google-bert/bert-large-uncased` | 336,226,108 | Apache-2.0 | 512 | yes | oldest baseline in the table; cheap to argue with |
| `dmis-lab/UltraBERT-380M` | 377,537,536 | Apache-2.0 | 32,768 | yes | same family as the pin; measured above |

### What a pin requires, and which candidates already fail it

The pin in `verification.py` verifies every file the loader reads by sha256, which
assumes the weights are a `safetensors` file. A checkpoint published only as
`pytorch_model.bin` is a pickle: loading it executes whatever the pickle says. Two
rows above (DeBERTa v3 large, BGE-M3) are in that state today, and so are many
older checkpoints on the hub.

That is not a licence problem, it is a supply-chain one, and it has a boring answer:
convert once, hash the result, publish the conversion recipe, and pin the converted
file — or leave the checkpoint off the shortlist. `google-bert/bert-large-uncased`,
`FacebookAI/roberta-large`, both ModernBERT sizes, GTE, E5, BGE-en-v1.5, mxbai,
arctic, Qwen3 and both UltraBERT sizes already ship `safetensors` and clear the gate.

### Deliberately not on the shortlist

| Checkpoint | Why not |
| ---------- | ------- |
| `jinaai/jina-embeddings-v3` | **CC-BY-NC-4.0** — non-commercial, so a Jevkit deployment that ships it is not free to use |
| `google/embeddinggemma-300m` | **Gemma licence**, not an OSI licence; redistribution and use carry terms a Jevkit operator cannot accept sight-unseen |
| `meta-llama/Llama-3.1-8B`, and every Llama-derived embedder | community licence, gated download, per-field acceptable-use terms |
| `Salesforce/SFR-Embedding-*`, `dunzhang/stella_*` | non-commercial licences on the weights |
| `Qwen/Qwen3-Embedding-4B` (4.02 B) and larger | Apache-2.0 and excellent on paper, but 8 GB of weights in float32 and a decoder forward pass per candidate — not a CPU product |

If the goal is a **teacher** for JEV-035 distillation rather than a bigger student,
the licence-clean options are `Qwen/Qwen3-8B` (8.19 B, Apache-2.0),
`allenai/OLMo-2-1124-13B` (13.7 B, Apache-2.0) and `mistralai/Mistral-7B-v0.3`
(7.25 B, Apache-2.0) — all verified above. Distillation still needs the teacher's
terms read, and a student cannot learn past its own vocabulary.

## The decision rule this page proposes

1. **Pin two, not five.** ~~`ultrabert-380m` and a cross-family sentence embedder~~
   Done differently, and better: `qwen3-embedding-0.6b` was pinned first because it
   is already trained for candidate similarity, so its zero-shot number exists
   before any training budget is spent. `ultrabert-380m` remains the same-family
   control — same tokenizer as the current pin, so a comparison isolates capacity.
2. **Freeze the suite before training.** The BANKING77 test split from
   `docs/benchmarks/banking77.md` (3,080 examples, pinned revision) plus the 21-example
   Jev set. Neither may be touched during tuning.
3. **Measure zero-shot first** (JEV-030.3): encode, score, report — no head training.
   A contrastive embedding model should beat a masked-LM base with no training at
   all, and four hours of head training will hide that.
4. **Then fine-tune the head** with the same recipe, seed and epoch budget as the
   150M run, and report Macro-F1 and P95 side by side. The decision is quality per
   millisecond, not quality.
5. **Only then** change `PINNED_CHECKPOINTS`, and record in `docs/status.md` what was
   measured, on which suite, with which encoder — the same rule that keeps the
   current numbers honest.

Until step 4 exists, the correct answer to "which bigger model is better" is: none of
them is, because none of them has been measured here.
