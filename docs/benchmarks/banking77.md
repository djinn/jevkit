# BANKING77: the first public suite, run locally

BANKING77 is the first public decision corpus this repository has actually run
end to end. The point of the run was not to win anything: it was to find out
whether the pipeline (fetch at a pinned revision, transform, train, serve,
benchmark, report with the data licence attached) works on real data, and to have
one number that is not the 21-example Jev comparison.

**Read the verdict first.** Macro-F1 is 0.8649, against a SPECS.md §10 target of
0.95. That is a miss, and the model behind it is the reference hashing encoder,
not UltraBERT. Nothing here is a competitive claim.

## The suite

| Field | Value |
| ----- | ----- |
| Corpus | `PolyAI/banking77` on Hugging Face |
| Revision | `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6` (fetched, then checked against the live revision) |
| Licence | CC-BY-4.0 |
| Size | 10,003 train / 3,080 test, 77 intents |
| Task | one customer message, 77 candidate intents offered, one answer |

`scripts/fetch_suite.py` refuses to run this suite if the upstream revision moves:
a benchmark that silently follows upstream is not a benchmark. It writes the
splits, a `manifest.json` recording the revision and per-file hashes, and a
`NOTICE.txt` carrying the attribution. Nothing under `data/suites/` is committed.

The suite is still **not a registered, verified suite** in `jevkit-bench suites`:
the repository has no reviewed task transformation for it. This run went through
`--data` with the transformed copy, which means the numbers are reproducible from
the commands below but are not a published leaderboard entry.

## The splits

The official test split is untouched: 3,080 examples (file `sha256 7e511ade238f…`,
the report's own dataset digest `2850f62eb4b2…`). The training budget came out of
the official train split, so validation never sees test examples:

| Split | Examples | Origin |
| ----- | -------- | ------ |
| train | 9,503 | official train, minus the validation carve-out |
| validation | 500 | carved from official train, seed 42, indices recorded in the manifest |
| test | 3,080 | official test, unmodified |

`scripts/fetch_suite.py --validation 500` performs the carve, so the split is not a
hand-made artefact: the manifest lists the 500 held-out indices, and the same
corpus and seed reproduce them. It refuses to carve anything out of the test
split, because that is the only split that makes the number comparable.

## Results

All models scored the same 3,080 test examples in the same order, seed 42. Each
accuracy carries a 95% percentile bootstrap interval over per-example outcomes.

| Model | Accuracy | 95% CI | Macro-F1 | Coverage | P95 |
| ----- | -------- | ------ | -------- | -------- | --- |
| majority (floor) | 0.0130 | 0.011–0.015 | 0.0003 | 100% | 0.009 ms |
| keyword overlap | 0.3594 | 0.350–0.370 | 0.3543 | 97.3% | 0.100 ms |
| TF-IDF centroid | 0.7786 | 0.771–0.787 | 0.7777 | 100% | 0.117 ms |
| **Jevkit** (reference encoder, head-only) | **0.8315** | 0.818–0.844 | **0.8649** | 89.3% | 13.803 ms |

Against the majority floor, keyword is +0.3464 accuracy (paired interval
0.3292–0.3623) and TF-IDF centroid +0.7656 (0.7497–0.7808); both intervals exclude
zero. Those differences say which baseline is better, not that either is good.
Jevkit was not part of this paired comparison: it was served over HTTP after the
baselines had been scored, and its interval is an independent one.

### Zero-shot encoders on the same split

No training, no head: encode the candidates once, encode the message, take the
nearest by cosine (`scripts/zero_shot_backbone.py`). This is the measurement that
says whether an encoder is worth pinning at all.

| Encoder, zero-shot | Accuracy | Macro-F1 |
| ------------------ | -------- | -------- |
| Qwen3-Embedding-0.6B, labels as written | 0.6737 | 0.6679 |
| Qwen3-Embedding-0.6B, labels as words | 0.6403 | 0.6228 |
| UltraBERT-150M (masked mean pooling) | 0.1211 | 0.1137 |

A contrastive encoder ranks candidates; a masked-LM encoder without training barely
beats the majority floor. Neither is a replacement for a fitted head — the hashing
encoder plus 9,503 training examples still scores 0.8315 — but it does say which
representation the head should sit on.

Fitting something on top of the Qwen3 features changes that ranking: a single linear
layer trained on the same 9,503 examples reaches **0.8912 accuracy and 0.8905
Macro-F1** on the same test split, above the 0.8315 / 0.8649 of the fine-tuned
hashing model. That probe is not Jevkit's head and the encoder may have seen the
corpus during pretraining; both caveats are in
[`qwen3-embedding-0.6b.md`](../backbones/qwen3-embedding-0.6b.md). Details:
[`docs/backbones/qwen3-embedding-0.6b.md`](../backbones/qwen3-embedding-0.6b.md).

### The backbone swap, at a training budget that fits

Swapping the encoder is the obvious next experiment, and it was run - at 1,500
training examples instead of 9,503, because the encoded feature matrix for the full
split does not fit in 62 GB of RAM (measured: ~19 MB per example, 77 candidates,
1,024 dimensions; see
[`qwen3-embedding-0.6b.md`](../backbones/qwen3-embedding-0.6b.md)).

Both rows use the same project recipe (20 epochs, early stopping, seed 42), the same
1,500 examples drawn from the 9,503 split, and the same **770-example label-stratified
sample** of the official test split (`test.jsonl[::4]`; the file is grouped by label,
so the first 500 rows contain only 13 of the 77 classes and are not a sample).

| Head, 1,500 training examples | Accuracy | Macro-F1 | Coverage | P50 / P95 |
| ----------------------------- | -------- | -------- | -------- | --------- |
| reference hashing encoder | **0.6597** | **0.7057** | 80.4% | 12.2 / 14.9 ms |
| Qwen3-Embedding-0.6B features | 0.5506 | 0.6351 | 61.3% | 250 / 323 ms |

**This is not an improvement, and it is not the headline number.** Three things are
true at once:

* At 32 times less training data the hashing head is far below its 0.8649, so both
  rows are a reduced-budget measurement, not a quality claim about either encoder.
* The Qwen3 head ranks better than it scores: on the requests it answered it was
  more accurate (selective accuracy 0.898 at 61% coverage, against 0.821 at 80%) and
  better calibrated (ECE 0.102 against 0.179). It abstains more because the
  abstention threshold was fitted on 500 validation examples and does not transfer,
  and accuracy here counts abstentions as wrong.
* Latency is 20 times the hashing head even with the new candidate cache, because
  every decision still encodes the question through a 0.6B-parameter transformer.
  Against the §10 200 ms CPU target, the Qwen3 row is **NOT MET** (P95 323 ms).

### Against the §10 targets

| Target | Required | Measured | Verdict |
| ------ | -------- | -------- | ------- |
| Macro-F1 | ≥ 0.95 | 0.8649 | **NOT MET** |
| Coverage | = 1.0 | 0.8929 | **NOT MET** |
| CPU P95 latency | ≤ 200 ms | 13.803 ms | MET |
| GPU P95 latency | ≤ 50 ms | — | not measured |

The latency row is honest but flattering: it is loopback HTTP to a local process,
and the encoder hashes word n-grams instead of running a transformer. The same
pipeline with a 0.6B-parameter encoder and 1,500 training examples measures 323 ms
P95 on the 770-example sample above, which is what the target looks like when a
transformer is actually in the loop.

## How the model was trained

`/tmp/b77proj`, a project made by `jevkit init` and pointed at the splits above:

| Field | Value |
| ----- | ----- |
| Encoder | reference hashing encoder, 262,144 dimensions (not UltraBERT) |
| Head | question-conditioned, single-label, 963,991 parameters |
| Training | head-only, 2 epochs, 9,503 examples, 133.1 s in the epoch loop (214.1 s total) |
| Validation Macro-F1 | 0.8662 → 0.8792 (best and last epoch) |
| Temperature | 0.050009, fitted on validation; NLL 0.2224 → 0.0046 |
| Abstention | threshold 1.0, validation coverage 0.88, selective risk 0.0545 |

**The calibration target was not met either.** The fitted abstention rule was
supposed to hold selective risk at 0.05; on validation it sits at 0.0545 at 88%
coverage, and the training report records `satisfied: false`. At threshold 1.0 the
rule only fires when nothing clears the bar, which is why the test run answered
89.3% of requests. That is a real abstention rate, not a decorated one, and the
accuracy above counts all 10.7% abstentions as wrong.

## Reproducing it

```bash
# 1. Fetch at the pinned revision, carving validation out of train (needs pyarrow)
python3 scripts/fetch_suite.py --suite banking77 --out data/suites/banking77 \
  --validation 500

# 2. Build a project on those splits. jevkit reads data/splits/{train,validation,test}.jsonl
jevkit init b77
cd b77 && mkdir -p data/splits
cp ../data/suites/banking77/{train,validation,test}.jsonl data/splits/
jevkit train --epochs 2 --offline
jevkit export --output ./dist

# 3. Serve it and measure it through the wire contract
jevkit serve --model ./dist --port 8099 &
jevkit-bench run --data ../data/suites/banking77/test.jsonl --model local-jev \
  --endpoint http://127.0.0.1:8099 --repeats 1 --out reports/banking77-jevkit

# 4. Compare baselines on the same file
jevkit-bench compare --data ../data/suites/banking77/test.jsonl \
  --train-data ../data/suites/banking77/train.jsonl \
  --model majority --model keyword --model tfidf-centroid --baseline majority
```

The numbers above come from this exact sequence. Repeating the benchmark against
the same exported model reproduces accuracy and Macro-F1 exactly (the adapter is
deterministic); only the latency percentile moves between runs, by a few
microseconds. The interval reflects the size of the test set, not run-to-run noise.

An earlier run used a validation carve made by hand instead of by
`--validation 500`. It scored higher (accuracy 0.8461, Macro-F1 0.8764) and is
*not* the number reported here: a split nobody can reconstruct is not a benchmark,
so the canonical carve replaced it rather than being quoted alongside it.

## Data licence

> BANKING77 is distributed under CC-BY-4.0 by PolyAI
> (`PolyAI/banking77`, revision `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`).
> Results reported here are derived from it; the attribution above travels with
> them.

That notice is not decoration, and it is not optional for a derived work: the
numbers in this page, and any CSV or slide made from them, inherit CC-BY-4.0's
attribution requirement. The benchmark writers put the same notice in every
report format (`## Data licence` in Markdown and HTML, `licence` /
`licence_revision` / `redistribution` columns in the CSV), and a file supplied with
`--data` that was never reviewed is reported as `unknown` rather than assumed
permissive.

## What this run does not establish

| Question | Answer |
| -------- | ------ |
| Is this UltraBERT? | **No.** The encoder hashes word n-grams. The pinned UltraBERT checkpoint (JEV-030) needs weights this repository does not ship, and no zero-shot runner exists |
| Is 0.8649 competitive? | **Unknown.** No published BANKING77 result was reproduced here, and §10.2 forbids a superiority claim from a single split and a single seed |
| Does it beat a trained transformer? | **Not shown.** The comparison is against three statistical baselines, not against a transformer |
| Is the abstention useful? | **Not yet.** Selective risk 0.0545 against a 0.05 target means the rule is firing without earning its coverage loss |
| Can this number be cited? | Only as "one local run of a reference-encoder model on BANKING77 at revision `1846984189f2`", with the licence notice and the caveat that the suite has no reviewed transformation in `jevkit-bench` |

The next honest step is the one the specification asks for and this run cannot
take: put UltraBERT behind the same head, keep the split and the harness fixed, and
report the delta. That is JEV-030.3 (zero-shot baseline) and JEV-033 (general
decision corpus), not a tuning exercise on this page.
