# UltraBERT-150M: what was verified

This page is the evidence behind the pin in
`jevkit/backbone/verification.py` (JEV-030). It records one artefact, the digests
that identify it, and the measurements that were taken on it. It is deliberately
narrow: a pin is a claim about **bytes**, and most of the interesting questions
about a model are not questions about its bytes.

Measured on 2026-12-04 on one machine: Linux CPU, Python 3.13.5, torch
2.15.0+cpu, transformers 5.25.1, no GPU present. Numbers from a different
machine will differ; the digests will not.

## The artefact

| Field | Value |
| ----- | ----- |
| Repository | [`dmis-lab/UltraBERT-150M`](https://huggingface.co/dmis-lab/UltraBERT-150M) |
| Revision (commit) | `545ac9d9c7aece444f014ada5a1e9818132b4d35` |
| Revision last modified | 2026-10-16 |
| Licence | Apache-2.0 (declared on the model card and in the repository metadata) |
| Parameters | 151,032,576 |
| Context | 32,768 positions (native); Jevkit truncates at 256 by default |
| Paper | arXiv 2610.15028 (as cited on the model card; the paper was not independently reviewed here) |

Licence reading: Apache-2.0 permits commercial use, modification and
redistribution provided the licence and notices travel with the artefact. That is
what "verified commercial use and redistribution rights" (030.3) means in this
repository: a licence file and a model card that say so, not legal advice. The
weights are **not** redistributed here - see [Distribution](#what-is-not-verified).

## Digests

Every file the loader reads, hashed with SHA-256. The pin is all-or-none: a
directory whose weights match but whose tokenizer does not is not this artefact.

| File | Bytes | SHA-256 |
| ---- | ----: | ------- |
| `model.safetensors` | 759,869,312 | `cade6bc9f5a0e7430a323fa2a0065a7d851b1751fa55b3df5a56212b6e084f44` |
| `config.json` | 1,717 | `fa964fef36aad5866bcbb9393a26644a9ab9403aeec8a76b8cf0803be93c59dc` |
| `tokenizer.json` | 3,523,470 | `38734bb17ef19f84c67b5eb5692bea19801ffd02cb5c5ffc11429e76b0242e08` |
| `tokenizer_config.json` | 765 | `3a612a73deb56eb875a917534a2436ee1934e0c6b9458e28b326cb3bfb4661a9` |

759,869,312 bytes is 151M parameters at 4 bytes each plus the three head tensors
that ride along in the checkpoint.

## Architecture, as loaded

From `config.json`, confirmed against the constructed model:

| Field | Value |
| ----- | ----- |
| `num_hidden_layers` | 24 |
| `hidden_size` | 768 |
| `num_attention_heads` / `num_key_value_heads` | 6 / 6 (no grouped-query reduction) |
| `head_dim` | 128 |
| `intermediate_size` | 1024 |
| `vocab_size` | 49,152 |
| `hidden_act` | SiLU |
| Normalisation | RMSNorm, `rms_norm_eps` 1e-6, no bias terms |
| Position encoding | RoPE, `rope_theta` alternating 10,000 and 2,560,000 by layer |
| Attention | `attention_windows` alternates `128, 128, null` - two 128-token windows then one global layer, repeated |
| `dtype` | float32 |
| `tie_word_embeddings` | false |

Two details are worth recording because someone will hit them:

* **The checkpoint carries a pretraining head.** Loading it with `AutoModel`
  reports `head.linear1.weight`, `head.linear2.weight` and `cls.weight` as
  unexpected keys - they are the masked-language-model head
  (`architectures: ["UltrabertForMaskedLM"]`) and are simply not instantiated.
  They are not evidence of a wrong checkpoint, and no Jevkit code uses them.
* **No remote code is executed.** The repository's `auto_map` points at
  `modeling_ultrabert.py`, but transformers 5.25.1 ships `UltrabertModel`
  natively, so loading succeeded with `trust_remote_code` unset. The load report
  names `UltrabertModel`, which is how that was confirmed. A future transformers
  release could change this; the pin is on the artefacts, not on the library, so
  the library version is recorded in `verified_by` instead.

## Measurements

### Load, inference and gradient flow (030.6, 030.9)

Through `transformers.AutoModel` directly, batch of two short sentences:

| Measurement | Result |
| ----------- | ------ |
| Load into memory | 0.91 s |
| First forward pass | 0.042 s |
| Second forward pass | 0.035 s |
| Output shape | `(2, 11, 768)`, all finite |
| Parameter tensors receiving gradient | 218 of 218 |
| Largest absolute gradient | 4.7e+01, no NaN or Inf in any gradient |
| Peak resident memory | 1,683 MB |

The backward pass used a synthetic loss (mean squared hidden state) because no
task head exists yet; the magnitude of the gradient therefore depends on that
loss and is the least meaningful number on this page. What it establishes is
that gradients reach every parameter - there is no detached or frozen block in
the path - which is what 030.9 asks.

A second run of the same script on the same machine gave 0.043 s and 0.034 s for
the forward passes, a largest gradient of 8.9e+01 and a peak of 1,422 MB. Treat
these as orders of magnitude, not constants: the machine was shared, and the
first forward pass pays for allocator warm-up.

### Through Jevkit's own encoder

`load_backbone("ultrabert-150m", checkpoint_path=...)` on the same snapshot:

| Measurement | Result |
| ----------- | ------ |
| Load, including hashing 760 MB of weights | 2.62 s |
| Embedding dimension | 768 |
| Non-zeros per vector | 768 (a dense vector, re-encoded as `SparseVector`) |
| L2 norm | 1.0 (unit, enforced by the encoder) |
| Cosine, two unrelated sentences | 0.600 (reference hashing encoder: 0.077) |
| Cosine, one sentence and its paraphrase | 0.818 (reference hashing encoder: 0.179) |

The two cosines are the reason this is worth wiring up. The reference hashing
encoder, on the same three sentences, gives 0.077 for the unrelated pair and 0.179
for the paraphrase: it separates them in neither direction, because the paraphrase
shares almost no tokens. UltraBERT puts the paraphrase at 0.818 and the unrelated
pair at 0.600 - both high in absolute terms, but the *gap* between them is what a
decision head can use. That is a statement about representations, not about
decision quality: see [docs/interop.md](../interop.md) for what a reference-encoder
deployment actually scores.

The 768 non-zeros are not a bug: UltraBERT produces a dense hidden state of 768
values, and `SparseVector` is the interface every encoder in this repository
implements, so the values are stored as a dense index range. Nothing is lost and
nothing is gained by the container type.

### Verification command

```console
$ jevkit backbone verify --checkpoint-dir ~/.cache/huggingface/hub/models--dmis-lab--UltraBERT-150M/snapshots/545ac9d9c7aece444f014ada5a1e9818132b4d35
ultrabert-150m: dmis-lab/UltraBERT-150M@545ac9d9c7ae
directory: /home/ss/.cache/.../snapshots/545ac9d9c7ae...
  model.safetensors      ok             cade6bc9f5a0 759,869,312 bytes
  config.json            ok             fa964fef36aa        1,717 bytes
  tokenizer.json         ok             38734bb17ef1    3,523,470 bytes
  tokenizer_config.json  ok             3a612a73deb5          765 bytes
verdict: this directory is the pinned artefact
```

Exit code 0 when every file matches, 1 when any file is missing or differs, so a
download job can branch on it. `jevkit backbone status` prints the pin, the
digests and the three things it does not prove. Neither command touches the
network.

To reproduce the numbers above: create a virtual environment, install
`torch==2.15.0` (CPU wheel) and `transformers==5.25.1`, download the snapshot at
revision `545ac9d9`, run `jevkit backbone verify`, then load through
`load_backbone` and print the vector. The scripts used were throwaway; the
commands they ran are the four above.

## What is not verified

This is the part that matters as much as the numbers.

| Question | Status |
| -------- | ------ |
| Apple MPS inference and training (030.7) | **Not verified.** No Apple silicon was available on the verifying machine. |
| CUDA and ROCm inference and training (030.8) | **Not verified.** No GPU was available. |
| 32K-context memory and latency (030.10) | **Not measured.** Every number here is at ≤256 tokens, the quickstart limit. Attention cost grows with the square of the sequence, so 32K is not "128 times the 256-token cost" in any direction. |
| Distribution of the weights | **Not done.** The weights are a separate 760 MB download; this repository ships the pin, not the artefact. |
| Zero-shot quality | **Not measured.** A pin says which bytes load. Whether those bytes make good decisions is JEV-038's question, and nothing in this repository answers it yet. |
| Tokenizer behaviour beyond truncation | Only used through `AutoTokenizer` at ≤256 tokens. Sentence-piece edge cases were not probed. |

The consequence is written into the code rather than only into this page:
`verification_status()` reports the blocker as *"JEV-030 artefact distribution,
zero-shot baseline and MPS/CUDA verification"*, `backbone_inventory()` says a
pinned backbone is **not available** when torch is missing, and `jevkit doctor`
prints both. A pin that made a model look finished would be worse than no pin.

## The next size up

`dmis-lab/UltraBERT-380M` (revision `671a38c0…`, Apache-2.0) is the same family one
size larger: identical tokenizer digests, identical architecture, 1024 hidden
instead of 768. It loads here — 377,537,536 parameters, 218/218 gradients, ~3.5 GB
peak RSS — but it is **not** pinned, and no quality number exists for it.

[`candidates.md`](candidates.md) lists it alongside twelve other permissive encoders
(ModernBERT-large, GTE-large, BGE, E5, Arctic, Qwen3-Embedding, Harrier, DeBERTa v3),
with licence, context, native-support and pin-readiness per row, the measured cost of
a 77-candidate decision at both sizes, and the decision rule that would have to be
followed before any of them replaced this pin.
