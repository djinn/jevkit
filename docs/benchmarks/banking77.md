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

### The backbone swap, on the full split

The same pipeline, the same 9,503 training examples, the same untouched 3,080-example
test set, seed 42, 5 epochs. The only difference is the encoder underneath the head:

| Head, 9,503 training examples | Accuracy | 95% CI | Macro-F1 | Coverage | ECE | P50 / P95 |
| ----------------------------- | -------- | ------ | -------- | -------- | --- | --------- |
| reference hashing encoder | **0.8516** | 0.839–0.864 | **0.8737** | 92.1% | 0.076 | 11.9 / 15.7 ms |
| Qwen3-Embedding-0.6B features | 0.6247 | 0.607–0.641 | 0.7049 | 67.8% | 0.079 | 261 / 311 ms |

Paired difference in accuracy, hashing minus Qwen3: **+0.2269, 95% interval
0.2088–0.2451** over the same examples. The interval excludes zero, so this is not a
sampling accident; the swap, as trained here, is a large regression.

**Why it is a regression, and what it is not.** The head on Qwen3 features is not
short of signal - it is short of fitting:

* **It is still improving when training stops.** Validation Macro-F1 ran 0.658,
  0.700, 0.731, 0.744, 0.737 across the five epochs and training loss fell 2.11 to
  1.03, against 0.084 for the hashing head. Five epochs of sparse AdaGrad is not
  enough for 1,024 dense dimensions plus hashed cross features.
* **The features separate the classes when something else fits them.** A linear
  probe on the same frozen features reached 0.8905 Macro-F1 on this test set with 60
  full-batch epochs of Adam ([`qwen3-embedding-0.6b.md`](../backbones/qwen3-embedding-0.6b.md)).
  The encoder is not the bottleneck; the head's optimiser and epoch budget are.
* **What it does answer, it answers as well as the hashing head.** Selective
  accuracy 0.9210 against 0.9242, at 67.8% coverage against 92.1%. Calibration error
  is comparable (0.079 against 0.076). The accuracy gap is mostly a coverage gap:
  the Qwen3 head's margins are narrower, the fitted abstention rule (threshold 1.0,
  target selective risk 0.05, `satisfied: false` for both) abstains on a third of the
  suite, and accuracy counts abstentions as wrong.
* **It is 20 times slower.** 311 ms P95 against 15.7 ms, with the candidate cache
  absorbing the 77 candidate encodings; what remains is one transformer forward pass
  per decision. Against the §10 200 ms CPU target this is a miss.

The reduced-budget run that came first is kept for the record: on 1,500 examples the
same two heads measured 0.5506 / 0.6351 (Qwen3) against 0.6597 / 0.7057 (hashing) on
a 770-example label-stratified sample, with the same shape of result.

The next experiments this points at are cheap to name and expensive to run: more
epochs (each is ~5.5 minutes at this size, and the feature encoding is ~40 minutes
once per run), a learning rate suited to dense features, or a head whose first layer
is a projection rather than 1,024 independent hashed weights. None of them is done,
so none of them is claimed.

### Against the §10 targets

| Target | Required | Measured | Verdict |
| ------ | -------- | -------- | ------- |
| Macro-F1 | ≥ 0.95 | 0.8649 | **NOT MET** |
| Coverage | = 1.0 | 0.8929 | **NOT MET** |
| CPU P95 latency | ≤ 200 ms | 13.803 ms | MET |
| GPU P95 latency | ≤ 50 ms | — | not measured |

The same targets for the head on Qwen3 features, measured on the full test split:
Macro-F1 0.7049 (NOT MET), coverage 0.678 (NOT MET, because it abstains), CPU P95
310.7 ms (**NOT MET**).

The latency row is honest but flattering: it is loopback HTTP to a local process,
and the encoder hashes word n-grams instead of running a transformer. With a
0.6B-parameter encoder in the loop it is 310.7 ms P95, which is the number that
target is actually about.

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
