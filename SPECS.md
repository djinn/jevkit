# **JEV Suite: Complete Product and Technical Specification**

**Version:** 1.0 Draft, plus Appendix A (v1.1)\
**Date:** 1 December 2026; Appendix A added 4 December 2026\
**Status:** Proposed implementation specification. Appendix A records what the first
benchmark of a rival decision model changed about the plan; it supersedes the
priorities in §48 and leaves the text of Parts I-IV as written.\
**Products:** JEV Bench and JEV Kit\
**Neural backbone:** UltraBERT 150M, subject to checkpoint verification\
**Deployment philosophy:** Local-first, air-gapped, hardware-accessible, independently verifiable.

## **1. Executive summary**

JEV Suite is an open, enterprise-oriented platform for benchmarking, training, deploying and maintaining small, high-performance structured decision models.

The objective is to challenge the assumption that intelligent enterprise decisions require large language models, expensive GPU infrastructure or external inference services.

JEV Suite consists of two independently shippable products.

## **JEV Bench**

Independent benchmark and evaluation platform for structured decision models.

Measures quality, latency, cost, reliability, memory and generalization.

## **JEV Kit**

Local training, knowledge compilation and deployment platform.

Turns proprietary enterprise data into a deployable decision engine.

JEV Kit incorporates a third internal subsystem, **JEV Compiler**, inspired by the *Weights as Code* research. It separates editable enterprise knowledge from trainable neural parameters.

The products share evaluation contracts but neither requires the other to be installed.

### **1.1 Flagship customer promise**

# **60 minutes**

From proprietary data to a benchmarked, deployable decision engine.

Ordinary 16 GB RAM laptop

Completely offline operation

No machine-learning expertise required

Reproducible benchmark and audit report

This promise is a release acceptance target, not an existing demonstrated capability. It applies to a defined reference workload and certified hardware.

## **2. Product objectives**

| Objective             | Requirement                                                     |
| --------------------- | --------------------------------------------------------------- |
| Accessibility         | Train and deploy on commodity hardware                          |
| Baseline intelligence | Competitive task-zero-shot decision quality                     |
| Specialization        | Outperform selected general-purpose models on proprietary tasks |
| Privacy               | No proprietary data leaves the enterprise                       |
| Efficiency            | Minimize training, inference and maintenance costs              |
| Transparency          | Provide independently reproducible results                      |
| Adaptability          | Update knowledge without unnecessary retraining                 |
| Reliability           | Support uncertainty, abstention and deterministic verification  |
| Portability           | Mac, Linux, NVIDIA, AMD and containerized environments          |
| Independence          | Ship JEV Bench and JEV Kit separately                           |

### **2.1 Non-goals**

JEV Suite is not intended to become a conversational assistant, general-purpose text generator, autonomous agent framework or foundation-model training platform.

Version 1 will support one neural backbone. It will not introduce multiple model-training architectures, distributed training clusters or mandatory cloud services.

## **3. Target customers**

| Customer                | Primary use case                                               |
| ----------------------- | -------------------------------------------------------------- |
| Banks                   | Transaction classification, fraud triage, compliance decisions |
| Insurance companies     | Claims routing, policy eligibility, escalation                 |
| Cybersecurity vendors   | Prompt classification, security policy enforcement             |
| Government              | Document classification, regulatory decisions                  |
| Healthcare enterprises  | Administrative routing and document classification             |
| Retailers               | Returns, customer intent, product categorization               |
| AI infrastructure teams | Model routing, guardrails and tool selection                   |
| Research teams          | Reproducible small-model benchmarking                          |

The initial audience is enterprise engineering teams that value predictable decisions, low inference costs, data sovereignty and measurable reliability.

## **4. System architecture**

Logical architecture. JEV Bench can evaluate JEV Kit or external models independently.

### **4.1 Architectural principles**

The neural model learns how to interpret and classify. The knowledge compiler provides editable facts and associations. The state engine preserves context. The deterministic engine performs calculations and enforces explicit rules.

No single component is expected to solve every problem.

# **Part I: JEV Bench**

## **5. Product definition**

JEV Bench is a vendor-neutral evaluation platform specializing in structured decisions rather than open-ended text generation.

It must support local encoder models, generative models, proprietary decision APIs, rules engines and hybrid architectures.

It must be useful even to organizations that never purchase or install JEV Kit.

### **5.1 Competitive positioning**

| Existing product      | Capability to match                    | JEV Bench differentiation                                 |
| --------------------- | -------------------------------------- | --------------------------------------------------------- |
| Promptfoo             | Model comparisons and regression tests | Decision-specific metrics and local training evaluation   |
| Inspect AI            | Reproducible evaluation                | Stateful decision and correction testing                  |
| LM Evaluation Harness | Standardized datasets and adapters     | Structured output, hardware and deployment measurements   |
| Hugging Face Evaluate | Reusable evaluation metrics            | Complete benchmark execution and certification            |
| BFCL                  | Structured function selection          | Broader classification, abstention and stateful decisions |

This is a competitive design target. A current feature-by-feature audit is required before claiming superiority over these products.

## **6. Benchmark datasets**

The benchmark must cover multiple dimensions of decision intelligence. Intent classification alone is insufficient.

### **6.1 Public benchmark suite**

| Dataset                                                                                                   | Capability                                                                 | Priority |
| --------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- | -------- |
| [BANKING77](https://huggingface.co/datasets/PolyAI/banking77?utm_source=chatgpt.com)                      | Fine-grained intent classification                                         | P0       |
| [CLINC150](https://huggingface.co/datasets/clinc/clinc_oos?utm_source=chatgpt.com)                        | Intent and out-of-scope rejection                                          | P0       |
| [MNLI](https://huggingface.co/datasets/nyu-mll/multi_nli?utm_source=chatgpt.com)                          | Entailment and contradiction                                               | P0       |
| [BoolQ](https://huggingface.co/datasets/google/boolq?utm_source=chatgpt.com)                              | Context-dependent binary decisions                                         | P0       |
| [ContractNLI](https://stanfordnlp.github.io/contract-nli/?utm_source=chatgpt.com)                         | Contract and policy interpretation                                         | P0       |
| [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions?utm_source=chatgpt.com) | Multi-label classification                                                 | P1       |
| [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive?utm_source=chatgpt.com)                   | Multilingual intent classification                                         | P1       |
| [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html?utm_source=chatgpt.com)                           | Structured tool selection                                                  | P1       |
| [LongBench](https://github.com/THUDM/LongBench?utm_source=chatgpt.com)                                    | Long-context understanding                                                 | P1       |
| [RULER](https://github.com/NVIDIA/RULER?utm_source=chatgpt.com)                                           | Long-context retrieval and aggregation                                     | P1       |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k?utm_source=chatgpt.com)                              | Numerical reasoning and calculation                                        | P1       |
| [HarmBench](https://github.com/centerforaisafety/HarmBench?utm_source=chatgpt.com)                        | Security and harmful-request classification, with suitable task adaptation | P2       |

Each dataset requires a documented task transformation, license review, pinned revision and immutable test manifest. Datasets designed for generative tasks must be evaluated in clearly defined decision-compatible formats.

### **6.2 Proprietary JEV benchmark suites**

Public datasets can be contaminated by model pretraining. JEV Bench must therefore develop its own evaluation suites.

| Suite           | Purpose                                                |
| --------------- | ------------------------------------------------------ |
| JEV Decision    | Unseen questions and candidate labels                  |
| JEV Enterprise  | Insurance, banking, policy and security decisions      |
| JEV Stream      | Sequential context and persistent memory               |
| JEV Edit        | Fact corrections and knowledge replacement             |
| JEV Calculate   | Deterministic calculations and recalculation           |
| JEV Abstain     | Ambiguous, incomplete and unanswerable inputs          |
| JEV FewShot     | Learning from small labelled datasets                  |
| JEV Adversarial | Distractors, conflicting evidence and malicious inputs |
| JEV Hardware    | Training and inference on commodity machines           |

### **6.3 Dataset governance**

Every benchmark dataset must have:

- Cryptographic hashes and versioned manifests.
- Explicit training, validation and test boundaries.
- Duplicate and near-duplicate detection.
- Group-aware and temporal splitting where applicable.
- Label definitions and documented ambiguity.
- Dataset provenance and license information.
- Hidden evaluation subsets for release certification.
- A mechanism to prevent test examples entering compiled knowledge.

## **7. Model comparison roster**

| Model or system               | Role                                                       |
| ----------------------------- | ---------------------------------------------------------- |
| UltraBERT + JEV decision head | Primary candidate                                          |
| Cloudflare Clef               | Specialized decision-model reference, pending verification |
| Jev                           | Direct decision-model reference, pending verification      |
| OpenAI GPT-family models      | Proprietary quality reference                              |
| Google Gemini-family models   | Proprietary quality reference                              |
| ModernBERT                    | Encoder architecture control                               |
| Conventional RAG classifier   | Knowledge retrieval control                                |
| SetFit                        | Few-shot classification baseline                           |
| TF-IDF + logistic regression  | Classical ML baseline                                      |
| Deterministic rules           | Non-neural baseline                                        |

JEV Kit remains UltraBERT-only. Supporting other models in JEV Bench does not introduce model optionality into JEV Kit.

Exact external model IDs, checkpoint sizes, access mechanisms and versions must be verified before inclusion in an official leaderboard. Previously discussed Clef and Jev variants are not assumed to be available or independently verified.

## **8. Evaluation modes**

| Mode                | Definition                                            |
| ------------------- | ----------------------------------------------------- |
| Task-zero-shot      | No target-task examples used in training or prompting |
| Few-shot            | Identical labelled example budget                     |
| Supervised          | Approved training split available                     |
| Knowledge-augmented | Identical approved knowledge corpus available         |
| Streaming           | Sequential inputs with no access to future events     |
| Knowledge editing   | Facts changed after initial training                  |
| Adversarial         | Conflicting, ambiguous or manipulated inputs          |

The pretrained JEV decision head may have received general decision training. Therefore, its zero-shot claims refer to unseen target tasks, not an untrained model.

## **9. Benchmark metrics**

### **9.1 Decision quality**

| Metric                     | Purpose                              |
| -------------------------- | ------------------------------------ |
| Accuracy                   | Overall correct decisions            |
| Macro-F1                   | Balanced performance across classes  |
| Micro-F1                   | Aggregate classification performance |
| Precision                  | False-positive control               |
| Recall                     | False-negative control               |
| Critical-class recall      | High-consequence decision accuracy   |
| AUROC / AUPRC              | Threshold-independent discrimination |
| Brier score                | Probability accuracy                 |
| Expected calibration error | Confidence reliability               |
| Abstention coverage        | Fraction of inputs answered          |
| Selective risk             | Error rate among answered inputs     |
| Schema validity            | Structured output compliance         |

### **9.2 Operational performance**

| Metric              | Measurement                           |
| ------------------- | ------------------------------------- |
| P50 latency         | Typical response time                 |
| P95 latency         | Production responsiveness             |
| P99 latency         | Tail behavior                         |
| Cold-start latency  | Initialization cost                   |
| Throughput          | Decisions per second                  |
| Peak RAM            | Host memory consumption               |
| Peak VRAM           | Accelerator memory consumption        |
| Training duration   | End-to-end training time              |
| Energy consumption  | Joules per decision, where measurable |
| Cost                | Cost per million decisions            |
| Model footprint     | Checkpoint and runtime size           |
| Knowledge footprint | Compiled storage and active memory    |

### **9.3 Stateful intelligence**

Measure fact retention, correction accuracy, stale-fact usage, evidence attribution, recalculation correctness, session isolation and degradation as stream length increases.

## **10. Benchmark reporting**

## **JEV Bench scorecard**

Illustrative targets

Relative decision quality

# **≥95%**

Of selected reference Macro-F1

Structured output validity

# **100%**

Including typed error responses

GPU P95 latency

# **≤50 ms**

Reference short-input workload

CPU P95 latency

# **≤200 ms**

Reference short-input workload

Training and deployment

# **≤60 min**

External data transfer

# **0 bytes**

These are proposed engineering thresholds. No benchmark measurements have yet established that UltraBERT meets them.

Reports must include per-class metrics, confusion matrices, confidence distributions, failure examples, latency percentiles, hardware specifications and reproducibility metadata.

Results must be exportable as JSON, CSV, Markdown and self-contained HTML.

### **10.1 Leaderboard design**

Separate leaderboards must exist for zero-shot, supervised, knowledge-augmented, streaming and hardware-efficiency results.

JEV Bench must not hide trade-offs behind a single aggregate score. It should identify Pareto-efficient models across quality, latency, memory and cost.

### **10.2 Statistical rigor**

Official runs must use repeated measurements, documented random seeds, paired confidence intervals and consistent test inputs.

Superiority claims require meaningful improvement on untouched data, not merely a higher point estimate.

# **Part II: JEV Kit**

## **11. Product definition**

JEV Kit enables enterprises to build specialized decision models from their own data using commodity computers.

It ships with a pretrained decision checkpoint, a training harness, a knowledge compiler, a stateful inference runtime, a local API and an integrated acceptance-test runner.

## **12. Neural model architecture**

### **12.1 Backbone**

UltraBERT 150M is the sole proposed backbone for version 1.

| Property           | Requirement                                      |
| ------------------ | ------------------------------------------------ |
| Architecture       | Bidirectional transformer encoder                |
| Parameter budget   | Approximately 150 million                        |
| Training framework | PyTorch                                          |
| Context handling   | Native context plus external state               |
| Fine-tuning        | Head-only and parameter-efficient methods        |
| Full fine-tuning   | Optional, where hardware permits                 |
| Output             | Structured decisions rather than generated prose |

The exact UltraBERT checkpoint, license, architecture, context limit and published benchmark advantages must be independently verified before implementation is locked.

### **12.2 Question-conditioned decision head**

A conventional classifier learns a fixed set of labels. JEV must also support questions and choices that were not present during task-specific training.

Example input:

```
{
  "question": "Should this insurance claim be approved?",
  "context": "The policy covers accidental damage.",
  "choices": [
    "APPROVE",
    "REJECT",
    "ESCALATE"
  ]
}
```

The decision head should support candidate scoring through question-context-choice representations, calibrated probabilities and an abstention mechanism.

The preferred initial implementation is a shared encoder that scores each candidate decision. Candidate batching must be supported to reduce latency.

### **12.3 Supported decision types**

| Type                 | Example                                   |
| -------------------- | ----------------------------------------- |
| Binary               | Approve or reject                         |
| Single-label         | Route to one department                   |
| Multi-label          | Identify multiple policy violations       |
| Ordinal              | Low, medium or high risk                  |
| Ranking              | Rank eligible suppliers                   |
| Entailment           | Supported, contradicted or unknown        |
| Tool selection       | Select an approved tool                   |
| Numerical comparison | Determine whether a threshold is exceeded |
| Abstention           | Insufficient evidence                     |

Tool selection does not authorize tool execution. Execution permissions remain outside the model.

## **13. Structured response contract**

```
{
  "schema_version": "1.0",
  "request_id": "req_001",
  "decision": "ESCALATE",
  "confidence": 0.94,
  "probabilities": {
    "APPROVE": 0.04,
    "REJECT": 0.02,
    "ESCALATE": 0.94
  },
  "abstained": false,
  "reason_codes": [
    "POLICY_LIMIT_EXCEEDED"
  ],
  "evidence": [
    {
      "source_id": "policy_42",
      "version": 17
    }
  ],
  "calculations": {
    "claim_amount": 18500,
    "policy_limit": 15000
  },
  "model_version": "jev-1.0",
  "knowledge_version": 17,
  "latency_ms": 24
}
```

This is an illustrative response. Confidence and latency values are not measured results.

Structured responses must be generated by deterministic serialization and schema validation rather than relying on a language model to produce valid JSON.

Evidence references must point to actual retrieved or extracted evidence. The system must not invent explanations.

## **14. Training data specification**

### **14.1 Supported formats**

CSV, JSONL, Parquet, Hugging Face datasets and locally extracted text are supported input formats.

Example CSV:

```
question,context,label
"Route this request","My card was declined","CARD_PAYMENT"
"Route this request","I lost my bank card","LOST_CARD"
"Is this claim eligible?","Policy expired","REJECT"
```

### **14.2 Training pipeline**

01

**Import**

Load local data and validate its schema.

02

**Inspect**

Detect duplicates, label imbalance and conflicting examples.

03

**Split**

Create leakage-safe training, validation and test sets.

04

**Baseline**

Measure the pretrained decision model.

05

**Compile**

Build approved enterprise knowledge tables.

06

**Train**

Fine-tune the decision head and selected parameters.

07

**Calibrate**

Optimize confidence and abstention thresholds.

08

**Evaluate**

Measure performance on untouched examples.

09

**Package**

Export the model, knowledge, configuration and audit report.

### **14.3 Training profiles**

| Profile    | Intended workload                         |
| ---------- | ----------------------------------------- |
| Quickstart | 50–500 labelled examples                  |
| Standard   | 500–10,000 examples                       |
| Advanced   | Larger datasets on supported accelerators |

JEV Kit must select a compatible configuration based on available memory, hardware, dataset size and sequence length.

The one-hour release promise applies to the defined quickstart certification workload, not arbitrary dataset sizes.

### **14.4 Training strategies**

The default strategy is to freeze most backbone parameters and train a lightweight decision head, followed by parameter-efficient fine-tuning if required.

Supported techniques should include class weighting, balanced sampling, early stopping, gradient accumulation, mixed precision, checkpoint recovery and knowledge distillation.

Full model pretraining is explicitly outside the laptop training promise.

### **14.5 Active learning**

After training, JEV Kit must identify examples where additional human labels would be valuable.

Prioritization should consider uncertainty, class imbalance, diversity, disagreement with deterministic rules and historical failure patterns.

The product should help enterprises decide what to label next, rather than simply demanding more data.

# **Part III: JEV Compiler**

## **15. Programmable knowledge architecture**

JEV Compiler is inspired by the [Weights as Code](https://weights-as-code.pages.dev?utm_source=chatgpt.com) research.

The central hypothesis is that a small neural network can become more capable when domain knowledge is stored outside its trainable parameters and accessed through an efficient, programmable mechanism.

This is an experimental extension of UltraBERT, not a demonstrated capability of the existing model.

### **15.1 Design objectives**

JEV Compiler must enable:

- Knowledge acquisition without gradient descent.
- Enterprise-specific terminology and associations.
- Editable facts and decision priors.
- Incremental knowledge updates.
- Efficient local storage and retrieval.
- Knowledge provenance, versioning and rollback.
- Measurable improvement over conventional retrieval.

### **15.2 Knowledge hierarchy**

Knowledge is separated by responsibility, update frequency and authority.

| Layer               | Update mechanism                | Retraining required |
| ------------------- | ------------------------------- | ------------------- |
| Neural backbone     | Parameter-efficient fine-tuning | Yes                 |
| Decision head       | Supervised training             | Yes                 |
| Compiled knowledge  | Incremental compilation         | No                  |
| Knowledge overlay   | Transactional editing           | No                  |
| Session state       | Event-driven updates            | No                  |
| Deterministic rules | Validated configuration changes | No                  |

## **16. Knowledge compilation pipeline**

The compiler must transform approved enterprise data into structured, searchable representations.

### **16.1 Compilation stages**

| Stage            | Responsibility                                         |
| ---------------- | ------------------------------------------------------ |
| Tokenization     | Normalize and tokenize source material                 |
| Extraction       | Identify facts, entities, terminology and associations |
| Canonicalization | Resolve equivalent names and identifiers               |
| Statistics       | Compute class-conditioned frequencies and associations |
| Indexing         | Build sparse lookup structures                         |
| Encoding         | Produce optional compact semantic representations      |
| Validation       | Identify contradictions and malformed entries          |
| Packaging        | Produce a versioned knowledge artifact                 |

### **16.2 Knowledge representation**

A knowledge artifact may contain sparse token associations, entity relationships, class priors, terminology mappings, typed facts, policy constraints and evidence references.

Example:

```
{
  "knowledge_id": "policy_limit_42",
  "type": "numeric_fact",
  "subject": "standard_claim",
  "predicate": "maximum_approval_amount",
  "value": 15000,
  "currency": "AUD",
  "source": "claims_policy_v17",
  "effective_from": "2026-12-01",
  "version": 17
}
```

### **16.3 Storage architecture**

| Component              | Proposed technology                      |
| ---------------------- | ---------------------------------------- |
| Knowledge metadata     | SQLite                                   |
| Sparse associations    | CSR matrices or equivalent sparse format |
| Large read-only tables | Memory-mapped files                      |
| Semantic lookup        | Local vector index, where justified      |
| Knowledge overlay      | Transactional SQLite tables              |
| Artifact manifests     | JSON with cryptographic hashes           |

The initial implementation should avoid requiring an external vector database or separate database server.

## **17. Neural and compiled knowledge fusion**

The proposed fusion mechanism combines neural representations with relevant compiled knowledge features.

Conceptually:

\\[ h\_{\text{fused}} = h\_{\text{encoder}} + g \odot P(k) \\]

Where:

- \\(h\_{\text{encoder}}\\) is the UltraBERT representation.
- \\(k\\) represents retrieved knowledge features.
- \\(P\\) projects those features into the appropriate representation space.
- \\(g\\) is a learned gate controlling knowledge contribution.

The fused representation is passed into the decision head.

The fusion mechanism must learn when external knowledge is useful and when it should be ignored. It must not assume every retrieved fact is relevant.

Explicit mandatory policies are enforced separately by the deterministic engine rather than relying on learned gates.

### **17.1 Required research experiments**

| Experiment | Configuration                                |
| ---------- | -------------------------------------------- |
| A          | UltraBERT + decision head                    |
| B          | UltraBERT + fine-tuning                      |
| C          | UltraBERT + conventional retrieval           |
| D          | UltraBERT + compiled knowledge               |
| E          | UltraBERT + fine-tuning + compiled knowledge |
| F          | Full hybrid with live knowledge editing      |

All experiments use identical permitted data, held-out evaluation sets and comparable hardware budgets.

### **17.2 Compiler promotion criteria**

Macro-F1 improvement

# **+3–5 pp**

Against the relevant neural baseline

Label efficiency

# **50%**

Fewer labels at equivalent quality

Knowledge footprint

# **≤512 MB**

Reference enterprise workload

Fact update latency

# **≤100 ms**

Inference overhead

# **≤20%**

Knowledge update

# **0**

Gradient steps for explicit fact edits

These are research targets. JEV Compiler must not become a mandatory production dependency until it demonstrates sufficient benefit over simpler retrieval and rules-based approaches.

# **Part IV: Stateful intelligence**

## **18. Context management**

Even a model with a large native context window eventually encounters memory, latency and context-quality constraints.

JEV must process inputs incrementally without requiring the entire historical context to be passed through UltraBERT on every decision.

### **18.1 Sliding-window architecture**

Active window position

**3–5**

Processed

Active

Pending

Illustrative window movement. Previously extracted facts remain available as subsequent windows are processed.

### **18.2 Context storage**

| Store             | Responsibility                                |
| ----------------- | --------------------------------------------- |
| Active window     | Current text and overlapping tokens           |
| Semantic cache    | Relevant representations from earlier windows |
| Typed fact store  | Entities, dates, amounts and conditions       |
| Evidence store    | Source spans and provenance                   |
| Calculation store | Derived values and dependencies               |
| Event log         | Chronological changes and corrections         |

The context cache is not merely a compressed text summary. Important facts must be retained in structured form.

### **18.3 Window configuration**

| Parameter                      | Proposed default                      |
| ------------------------------ | ------------------------------------- |
| Window size                    | 2,048 tokens                          |
| Window overlap                 | 256 tokens                            |
| Maximum active retrieved facts | 64                                    |
| Session persistence            | Enabled                               |
| Cache eviction                 | Relevance and recency                 |
| Critical fact eviction         | Disabled unless explicitly superseded |

Defaults must be tuned against measured quality and memory usage.

## **19. Deterministic calculation engine**

Calculations must be performed by deterministic software rather than by neural inference.

Supported operations include arithmetic, aggregation, percentage calculations, date comparisons, currency-aware comparisons, threshold evaluation and approved business formulas.

### **19.1 Dependency tracking**

### **Live recalculation example**

Insurance claim policy decision

Claim amount

**A$12,000**

Deductible

**A$1,000**

Approval limit

**A$15,000**

Calculated exposure

# **A$11,000**

WITHIN LIMIT

Change any input. The dependent calculation and decision update without retraining. Being within the limit does not establish overall claim eligibility.

The engine must maintain a dependency graph so that corrections invalidate and recompute affected derived values.

### **19.2 Correction semantics**

If an incoming event corrects a previously stored fact, the system must preserve the historical value for auditing, mark it as superseded, update the active state, invalidate dependent calculations and reevaluate affected decisions.

Contradictory facts must not be silently overwritten without an explicit authority or precedence rule.

### **19.3 Streaming acceptance tests**

| Test                                 | Expected behavior              |
| ------------------------------------ | ------------------------------ |
| Early fact referenced much later     | Correct fact retrieved         |
| Fact corrected in subsequent window  | Old fact superseded            |
| Numerical input changed              | Dependent calculations updated |
| Conflicting authoritative sources    | Conflict reported or escalated |
| Missing required information         | Abstention                     |
| Session restarted                    | State recovered correctly      |
| Two customers processed concurrently | Complete state isolation       |

# **Part V: Developer and customer experience**

## **20. Command-line interface**

JEV must provide a consistent CLI without requiring customers to write Python code.

The following commands define the proposed interface. They are not implemented commands yet.

### **20.1 Hardware diagnostics**

```
jev doctor
```

Expected report:

```
JEV Hardware Diagnostics

Platform: macOS ARM64
RAM: 16 GB
Accelerator: Apple MPS
Offline dependencies: Available
Training profile: Quickstart
Recommended precision: FP32
Estimated memory: Pending workload analysis

Status: READY
```

The command must verify hardware compatibility, available memory, accelerator support, dependency versions, storage, model artifacts and offline readiness.

### **20.2 Create a project**

```
jev init insurance-classifier
```

### **20.3 Import and inspect data**

```
jev data import claims.csv
jev data inspect
jev data split
```

### **20.4 Train a model**

```
jev train \
  --profile quickstart \
  --offline \
  --resume auto
```

### **20.5 Compile enterprise knowledge**

```
jev knowledge compile \
  --source ./policies \
  --offline
```

### **20.6 Evaluate**

```
jev evaluate --split test
```

### **20.7 Export**

```
jev export \
  --format bundle \
  --output ./dist
```

### **20.8 Deploy**

```
jev serve \
  --model ./dist \
  --host 127.0.0.1 \
  --port 8080
```

### **20.9 Independent benchmarking**

```
jev-bench run \
  --suite banking77 \
  --model local-jev \
  --offline
```

### **20.10 Knowledge updates**

```
jev knowledge update \
  --file policy-update.json

jev knowledge diff

jev knowledge rollback \
  --version 16
```

## **21. Guided customer workflow**

A non-expert customer should be able to use a single command for the complete journey.

```
jev quickstart \
  --data claims.csv \
  --offline \
  --deploy
```

This command orchestrates hardware diagnostics, data validation, baseline evaluation, training, calibration, testing, export and local deployment.

The workflow must produce a clear report even if the model fails to improve.

### **21.1 Customer-facing training report**

## **Training results**

Example report

Illustrative insurance classification workload

Before training

# **78.4%**

Macro-F1

After training

# **94.1%**

+15.7 percentage points

Baseline

78.4%

Fine-tuned

91.8%

Knowledge-augmented

94.1%

Training examples

**500**

Held-out examples

**200**

Total duration

**42 minutes**

External data transfer

**0 bytes**

All numbers are synthetic examples of the intended reporting experience, not actual benchmark results.

## **22. REST API**

| Method | Endpoint                   | Purpose                           |
| ------ | -------------------------- | --------------------------------- |
| POST   | `/v1/decide`               | Structured decision               |
| POST   | `/v1/decide/batch`         | Batch inference                   |
| POST   | `/v1/sessions`             | Create stateful session           |
| POST   | `/v1/sessions/{id}/events` | Append context or correction      |
| GET    | `/v1/sessions/{id}/state`  | Retrieve authorized session state |
| DELETE | `/v1/sessions/{id}`        | Remove session                    |
| POST   | `/v1/knowledge/update`     | Update approved knowledge         |
| GET    | `/v1/models`               | Model metadata                    |
| GET    | `/v1/health`               | Runtime health                    |
| GET    | `/v1/metrics`              | Operational metrics               |

### **22.1 Inference example**

```
curl http://localhost:8080/v1/decide \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Which department should handle this?",
    "context": "My credit card was stolen.",
    "choices": [
      "FRAUD",
      "PAYMENTS",
      "GENERAL_SUPPORT"
    ]
  }'
```

The API must support request limits, timeouts, authentication, concurrency controls, typed errors and deterministic schema validation.

## **23. Python SDK**

```
from jev import DecisionEngineengine = DecisionEngine.load(    "./dist",    offline=True)result = engine.decide(    question="Should this claim be escalated?",    context="Claim amount is AUD 18,500.",    choices=["APPROVE", "REJECT", "ESCALATE"])print(result.decision)print(result.confidence)
```

The SDK must support synchronous and asynchronous inference, batching, stateful sessions and local model lifecycle management.

# **Part VI: Hardware and deployment**

## **24. Hardware support matrix**

| Platform               | Training          | Inference         | Priority |
| ---------------------- | ----------------- | ----------------- | -------- |
| Apple Silicon macOS    | PyTorch MPS / CPU | MPS / CPU         | P0       |
| Intel macOS            | CPU               | CPU               | P1       |
| Ubuntu x86-64          | CPU               | CPU               | P0       |
| Ubuntu ARM64           | CPU               | CPU               | P1       |
| NVIDIA GPU             | CUDA              | CUDA              | P0       |
| AMD GPU                | ROCm              | ROCm              | P0       |
| Windows WSL2           | Supported backend | Supported backend | P1       |
| Docker CPU             | CPU               | CPU               | P0       |
| Docker NVIDIA          | CUDA              | CUDA              | P0       |
| Docker AMD             | ROCm              | ROCm              | P0       |
| Air-gapped environment | Certified backend | Certified backend | P0       |

AMD support must be limited to explicitly tested GPU, operating system and ROCm combinations. Generic AMD compatibility must not be advertised.

## **25. Reference hardware profiles**

| Profile            | Configuration                             |
| ------------------ | ----------------------------------------- |
| Minimum laptop     | 16 GB RAM, CPU-only                       |
| Apple laptop       | Apple Silicon, 16 GB unified memory       |
| Desktop            | 32 GB RAM, modern multicore CPU           |
| NVIDIA workstation | Supported GPU with 8 GB or more VRAM      |
| AMD workstation    | Supported ROCm GPU with 8 GB or more VRAM |
| Enterprise server  | 64 GB RAM or greater                      |

The hardware requirements are proposed certification profiles. Actual supported workload sizes must be established experimentally.

## **26. Training and inference optimization**

JEV must evaluate dynamic padding, candidate batching, sequence bucketing, mixed precision, gradient accumulation, parameter-efficient training, checkpoint reuse, quantized inference and memory-mapped knowledge.

ONNX export and optimized CPU inference should be supported where the verified UltraBERT architecture and runtime operators permit.

Quantized models must pass quality regression tests before being distributed.

## **27. Air-gapped distribution**

An offline distribution bundle must contain the approved model checkpoint, tokenizer, runtime dependencies, platform-specific packages, dataset utilities, documentation, licenses, hashes and software bill of materials.

Example:

```
jev-offline-bundle/
├── manifest.json
├── checksums.sha256
├── signatures/
├── models/
├── tokenizers/
├── wheels/
├── containers/
├── documentation/
├── licenses/
├── sbom/
└── install.sh
```

The installer must not attempt to contact package repositories, model hubs, telemetry services or license-validation servers.

## **28. Container distribution**

Proposed container variants:

```
jev-kit:1.0-cpu
jev-kit:1.0-cuda
jev-kit:1.0-rocm
jev-bench:1.0-cpu
jev-bench:1.0-cuda
jev-bench:1.0-rocm
```

Container images must use pinned dependencies, non-root execution, minimal privileges, documented resource requirements and offline-import support.

Apple MPS training must use the native macOS runtime. Linux Docker containers on macOS must not be advertised as having native MPS acceleration.

## **29. Training documentation**

Every supported hardware profile must have a complete, tested guide.

| Guide                 | Required coverage                                     |
| --------------------- | ----------------------------------------------------- |
| Apple Silicon         | Native installation, MPS, memory limits               |
| Ubuntu CPU            | Python environment, CPU optimization                  |
| NVIDIA                | Drivers, CUDA compatibility, mixed precision          |
| AMD                   | ROCm compatibility, supported hardware                |
| Docker                | Image import, volumes, accelerator access             |
| Air-gapped            | Artifact transfer, verification, offline installation |
| Enterprise deployment | Authentication, backup, monitoring                    |
| Troubleshooting       | Known errors and tested recovery procedures           |

Every guide must include exact tested versions, commands, expected outputs, estimated resource usage and recovery instructions.

Documentation examples must be exercised automatically wherever possible.

# **Part VII: Security, governance and reliability**

## **30. Security requirements**

| Control           | Requirement                                           |
| ----------------- | ----------------------------------------------------- |
| Network isolation | No outbound connections in offline mode               |
| Telemetry         | Disabled by default                                   |
| Data sovereignty  | Customer data remains within approved boundaries      |
| Authentication    | Required for non-local deployment                     |
| Authorization     | Role-based access to administrative operations        |
| Encryption        | Support encrypted storage and TLS                     |
| Model integrity   | Signed artifacts and verified hashes                  |
| Dependencies      | Pinned versions and vulnerability scanning            |
| Supply chain      | Software bill of materials                            |
| Tenant isolation  | Separate knowledge and session namespaces             |
| Secrets           | No plaintext secrets in reports or logs               |
| Audit             | Versioned and tamper-evident records                  |
| Deletion          | Remove data, caches and derived artifacts as required |

External proprietary models may only receive approved data through explicitly enabled adapters. Offline benchmarks must not invoke external APIs.

## **31. Decision governance**

JEV must distinguish between neural recommendations, deterministic policy enforcement, uncertainty and human escalation.

A high-confidence neural prediction must never override an explicit mandatory policy unless the configured governance contract permits it.

High-consequence workflows must support human review.

### **31.1 Decision precedence**

**1. Mandatory constraints**

Security, permissions and non-negotiable policies.

**2. Authoritative facts**

Verified enterprise knowledge and valid corrections.

**3. Deterministic calculations**

Validated formulas, thresholds and dependencies.

**4. Neural classification**

Interpretation, generalization and candidate scoring.

**5. Abstention or escalation**

When evidence is insufficient or decisions conflict.

## **32. Observability**

JEV must expose operational metrics through a local metrics endpoint and structured logs.

Required metrics include request volume, error rates, latency distributions, abstention rates, class distribution, confidence drift, knowledge lookup failures, memory utilization, training progress and model-version distribution.

Customer content must not be logged by default.

## **33. Model lifecycle management**

Every deployment artifact must contain a model version, training-data manifest, knowledge version, calibration configuration, decision schema, runtime configuration and benchmark report.

Supported lifecycle operations include deployment, rollback, shadow evaluation, champion-challenger testing, regression detection and model retirement.

### **33.1 Drift detection**

Monitor changes in input distribution, predicted classes, confidence, abstention and confirmed decision errors.

The system should recommend retraining when evidence supports it, rather than automatically retraining whenever new data arrives.

# **Part VIII: Automated acceptance testing**

## **34. The flagship release gate**

This is the primary engineering acceptance test for JEV Kit.

A non-expert customer must be able to complete the reference workflow on a certified 16 GB laptop, entirely offline, within 60 minutes.

## **End-to-end time budget**

# **60 min**

Maximum duration

5

3

5

5

30

7

5

Installation

5 min

Hardware diagnostics

3 min

Data validation

5 min

Baseline evaluation

5 min

Training and optional compilation

30 min

Held-out evaluation

7 min

Export and deployment

5 min

Proposed time allocation. The clock starts with the verified offline distribution bundle already available locally.

## **35. Reference workload**

The initial quickstart certification workload is proposed as:

| Parameter               | Reference                           |
| ----------------------- | ----------------------------------- |
| Dataset                 | BANKING77-derived stratified subset |
| Training examples       | 500                                 |
| Validation examples     | 200                                 |
| Test examples           | 500                                 |
| Maximum sequence length | 256 tokens                          |
| Backbone                | UltraBERT 150M                      |
| Training method         | Head-only or parameter-efficient    |
| Hardware                | Certified 16 GB laptop              |
| Network                 | Disabled                            |
| Repetitions             | Three independent runs              |

A separate full-dataset BANKING77 benchmark and CLINC150 benchmark must establish broader model quality.

The small quickstart workload proves the customer experience. It does not establish full-scale training performance.

## **36. Automated release checklist**

Release certification progress

# **0 / 22**

Pending verification

**Installation**

Offline bundle signature and hashes verified

Clean installation without network access

Hardware diagnostics complete

**Training**

Data imported and validated automatically

Training and test data remain isolated

Pretrained baseline evaluated

Fine-tuning completes successfully

Interrupted training resumes from checkpoint

**Decision quality**

Held-out evaluation completed

Confidence calibration measured

Structured response schema validated

Critical-class regression checks passed

Abstention behavior verified

**Knowledge and state**

Knowledge updates preserve provenance

Fact corrections invalidate stale calculations

Streaming sessions remain isolated

Knowledge rollback tested

**Deployment**

Exported artifact loads successfully

Local inference API responds correctly

Audit report generated

No outbound network connections observed

Three clean reference runs within 60 minutes

&#x20;Copy acceptance statusInteractive tracking only. Actual certification requires automated test evidence and signed run reports.

## **37. Performance acceptance thresholds**

| Metric                             | Proposed threshold                                          |
| ---------------------------------- | ----------------------------------------------------------- |
| Task-zero-shot Macro-F1            | At least 95% of selected reference score on agreed tasks    |
| Supervised proprietary quality     | Statistically supported improvement over selected reference |
| Critical-class recall              | At least 95% on designated reference tasks                  |
| Expected calibration error         | At most 0.05                                                |
| Schema validity                    | 100%                                                        |
| Deterministic calculation accuracy | 100% on supported valid operations                          |
| Knowledge correction accuracy      | At least 99% on unambiguous fact edits                      |
| CPU P95 latency                    | At most 200 ms on reference short-input workload            |
| GPU P95 latency                    | At most 50 ms on reference short-input workload             |
| End-to-end quickstart              | At most 60 minutes                                          |
| Offline outbound traffic           | Zero                                                        |
| Session isolation violations       | Zero                                                        |

Quality targets must be calibrated to each benchmark and business consequence. For example, 95% critical recall may be inadequate for a high-risk production workflow.

## **38. Cost and efficiency benchmarking**

JEV Bench must allow customers to compare local infrastructure costs with external API costs using their own workload assumptions.

## **Decision inference economics**

Interactive workload cost modelMonthly decisions

API cost per 1,000 decisions ($)

Local decisions per second

Local infrastructure cost/hour ($)

Utilization

**50%**

External API / month

# **$1,000.00**

Local compute / month

# **$5.56**

External API

Local compute

Estimated monthly difference

## **$994.44**

Illustrative assumptions, not vendor pricing or measured JEV throughput. Excludes training, engineering, storage, minimum server uptime and maintenance unless included in the hourly cost.

# **Part IX: Implementation architecture**

## **39. Technology stack**

| Component             | Technology                                          |
| --------------------- | --------------------------------------------------- |
| Primary language      | Python 3.11+                                        |
| Neural training       | PyTorch                                             |
| Model integration     | Hugging Face Transformers, subject to compatibility |
| Efficient fine-tuning | PEFT or equivalent                                  |
| Data ingestion        | PyArrow, Pandas                                     |
| Dataset integration   | Hugging Face Datasets                               |
| Validation            | Pydantic                                            |
| API                   | FastAPI                                             |
| CLI                   | Typer                                               |
| Sparse operations     | NumPy, SciPy                                        |
| Local persistence     | SQLite                                              |
| Model serialization   | Safetensors                                         |
| Optimized inference   | ONNX Runtime where supported                        |
| Metrics               | Prometheus-compatible                               |
| Testing               | Pytest                                              |
| Packaging             | Python wheels and OCI containers                    |
| Documentation         | MkDocs                                              |
| CI/CD                 | GitHub Actions or equivalent self-hosted runners    |

The initial stack deliberately avoids Kubernetes, distributed databases and mandatory infrastructure services.

## **40. Repository structure**

```
jev-suite/
├── packages/
│   ├── jev-contracts/
│   ├── jev-bench/
│   │   ├── adapters/
│   │   ├── datasets/
│   │   ├── metrics/
│   │   ├── runners/
│   │   ├── reports/
│   │   └── leaderboard/
│   └── jev-kit/
│       ├── backbone/
│       ├── decision_head/
│       ├── training/
│       ├── calibration/
│       ├── compiler/
│       │   ├── sparse_tables/
│       │   ├── extraction/
│       │   ├── fusion/
│       │   └── edit_overlay/
│       ├── context/
│       ├── calculations/
│       ├── policies/
│       ├── inference/
│       ├── export/
│       ├── api/
│       └── cli/
├── benchmarks/
│   ├── public/
│   ├── enterprise/
│   ├── streaming/
│   ├── knowledge_editing/
│   └── hardware/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── security/
│   ├── regression/
│   └── acceptance/
├── containers/
│   ├── cpu/
│   ├── cuda/
│   └── rocm/
├── scripts/
│   ├── build_offline_bundle/
│   └── verify_artifacts/
├── docs/
│   ├── quickstart/
│   ├── hardware/
│   ├── training/
│   ├── deployment/
│   └── benchmarking/
└── specifications/
```

A monorepo is proposed for engineering convenience. JEV Bench and JEV Kit must still produce separate installation packages and release artifacts.

## **41. Configuration contract**

```

specification: "jev/1.0"

project:
  name: enterprise-decision-engine
  offline: true

model:
  backbone: ultrabert-150m
  checkpoint: VERIFY_AND_PIN
  revision: VERIFY_AND_PIN
  decision_head: question_conditioned
  max_sequence_length: 256

training:
  profile: quickstart
  method: parameter_efficient
  epochs: 3
  seed: 42
  early_stopping: true
  resume: auto
  max_duration_minutes: 30

knowledge:
  enabled: false
  experimental: true
  backend: sparse_tables
  max_artifact_size_mb: 512
  editable_overlay: true
  provenance_required: true

context:
  enabled: true
  window_tokens: 2048
  overlap_tokens: 256
  persistent_state: true

calculation:
  deterministic: true
  dependency_tracking: true
  arbitrary_code_execution: false

decision:
  calibration: true
  abstention: true
  enforce_schema: true
  policy_precedence: true

evaluation:
  suites:
    - banking77
    - clinc150
    - jev_decision
  split: test
  repeat_runs: 3

deployment:
  host: 127.0.0.1
  port: 8080
  telemetry: false

acceptance:
  max_duration_minutes: 60
  reference_ram_gb: 16
  outbound_network_connections: 0

```

The compiler is disabled by default until the experimental promotion criteria are satisfied.

# **Part X: Competitive differentiation**

## **42. JEV Kit versus existing approaches**

| Capability                               | Traditional fine-tuning | Conventional RAG    | JEV Kit target      |
| ---------------------------------------- | ----------------------- | ------------------- | ------------------- |
| Specialized classification               | Yes                     | Variable            | Yes                 |
| Learn new decision patterns              | Yes                     | Limited             | Yes                 |
| Update explicit facts without retraining | Limited                 | Yes                 | Yes                 |
| Deterministic calculations               | External                | External            | Integrated          |
| Persistent typed context                 | External                | Variable            | Integrated          |
| Commodity hardware training              | Model-dependent         | Usually unnecessary | Core requirement    |
| Structured decisions                     | Task-dependent          | Variable            | Native              |
| Independent benchmarking                 | External                | External            | Integrated contract |
| Air-gapped operation                     | Possible                | Possible            | Certified workflow  |
| Non-expert guided training               | Variable                | Variable            | Core requirement    |
| Abstention and calibration               | Variable                | Variable            | Mandatory           |

### **42.1 Competitive products to evaluate**

| Product                     | What JEV must learn from it               |
| --------------------------- | ----------------------------------------- |
| Hugging Face SetFit         | Few-shot learning and accessible training |
| Hugging Face AutoTrain      | Guided training workflows                 |
| Ludwig                      | Declarative model configuration           |
| AutoGluon                   | Automated training and model evaluation   |
| spaCy                       | Efficient production NLP                  |
| Promptfoo                   | Regression and adversarial evaluation     |
| Inspect AI                  | Evaluation reproducibility                |
| Conventional RAG frameworks | Knowledge retrieval and provenance        |

The differentiation is not that individual capabilities are unprecedented. It is the combination of structured decision intelligence, local training, editable knowledge, stateful calculations and independently measurable quality.

## **43. Exceeding customer expectations**

JEV should provide more than a successful training run.

It must help customers understand whether their dataset is suitable, identify bad labels, establish whether training improved the model, discover which examples to label next and determine whether a simpler rule would perform better.

The customer must be able to answer five questions after every run:

1. What did the model learn?
2. Where does it still fail?
3. How much does it cost to operate?
4. What should we teach it next?
5. Can we reproduce this result without the original engineer?

A product that cannot answer those questions transfers technical risk to the customer.

# **Part XI: Delivery roadmap**

## **44. Implementation phases**

0

**Technical verification**

Week 1

Verify UltraBERT checkpoint, licensing, hardware compatibility, competitor APIs and dataset access.

1

**Benchmark foundation**

Weeks 2–3

Implement dataset contracts, adapters, metrics, baseline models and reproducible reports.

2

**Decision model**

Weeks 3–5

Train the general question-conditioned decision head and evaluate unseen decisions.

3

**Local training kit**

Weeks 5–7

Build data validation, fine-tuning, calibration, packaging and local inference.

4

**Knowledge compiler research**

Weeks 6–9

Implement sparse knowledge, gated fusion, editable overlays and controlled ablation experiments.

5

**Stateful intelligence**

Weeks 8–10

Implement sliding windows, typed facts, corrections and deterministic recalculation.

6

**Hardware certification**

Weeks 10–12

Certify native Mac, Ubuntu, NVIDIA, AMD, Docker and offline workflows.

7

**Enterprise release**

Weeks 12–14

Complete security testing, documentation, acceptance automation and independent releases.

The 14-week roadmap is an indicative planning assumption, not an engineering estimate based on an inspected codebase or assigned team.

JEV Bench can release independently once its own acceptance criteria pass. JEV Kit need not wait for every external model adapter or experimental compiler feature.

## **45. Prioritized engineering backlog**

| ID      | Deliverable                                   | Priority    |
| ------- | --------------------------------------------- | ----------- |
| JEV-001 | Automated 60-minute acceptance harness        | P0          |
| JEV-002 | UltraBERT checkpoint and license verification | P0          |
| JEV-003 | Shared decision schema                        | P0          |
| JEV-004 | Dataset manifests and leakage prevention      | P0          |
| JEV-005 | Benchmark scoring engine                      | P0          |
| JEV-006 | Classical ML and rules baselines              | P0          |
| JEV-007 | External model adapter contract               | P0          |
| JEV-008 | Question-conditioned decision head            | P0          |
| JEV-009 | General decision pretraining recipe           | P0          |
| JEV-010 | Local fine-tuning pipeline                    | P0          |
| JEV-011 | Hardware diagnostics                          | P0          |
| JEV-012 | Offline distribution bundle                   | P0          |
| JEV-013 | Structured inference API                      | P0          |
| JEV-014 | Confidence calibration and abstention         | P0          |
| JEV-015 | Benchmark and training reports                | P0          |
| JEV-016 | Sliding-window context engine                 | P0          |
| JEV-017 | Typed fact and evidence store                 | P0          |
| JEV-018 | Deterministic calculation engine              | P0          |
| JEV-019 | Knowledge compiler prototype                  | P0 Research |
| JEV-020 | Learned knowledge fusion                      | P0 Research |
| JEV-021 | Knowledge editing and rollback                | P1          |
| JEV-022 | Active learning recommendations               | P1          |
| JEV-023 | Multilingual benchmark                        | P1          |
| JEV-024 | Public benchmark leaderboard                  | P1          |
| JEV-025 | Quantized inference exports                   | P1          |
| JEV-026 | Model drift detection                         | P1          |
| JEV-027 | Enterprise administrative interface           | P2          |
| JEV-028 | Additional neural backbones                   | Deferred    |

# **Part XII: Risks and unresolved research questions**

## **46. Technical risk register**

| Risk                                             | Severity | Mitigation                                                     |
| ------------------------------------------------ | -------- | -------------------------------------------------------------- |
| UltraBERT checkpoint unavailable or incompatible | Critical | Verify before architecture freeze                              |
| Pretrained decision head lacks zero-shot quality | High     | General decision training and unseen-task evaluation           |
| Laptop training exceeds 60 minutes               | High     | Freeze parameters, reduce workload and optimize                |
| Public benchmark contamination                   | High     | Hidden and temporal evaluation suites                          |
| Compiled knowledge fails to improve quality      | High     | Compare against conventional retrieval and disable if inferior |
| Knowledge tables consume excessive memory        | High     | Sparse representations and explicit storage budgets            |
| Fact extraction introduces incorrect knowledge   | High     | Typed validation, provenance and human approval                |
| External competitor APIs unavailable             | Medium   | Adapter abstraction and explicit availability status           |
| AMD hardware incompatibility                     | Medium   | Certify exact hardware combinations                            |
| Confidence scores become misleading              | High     | Calibration, selective risk and abstention                     |
| Stateful memory accumulates errors               | High     | Correction semantics and long-stream testing                   |
| Proprietary data enters external benchmarks      | Critical | Offline isolation and explicit export controls                 |

## **47. Important research questions**

Before making strong product claims, JEV must establish whether:

- UltraBERT can generalize to genuinely unseen decision labels.
- General decision training can approach specialized proprietary classifiers.
- Programmable knowledge improves classification more than ordinary retrieval.
- The same quality can be achieved using significantly fewer labelled examples.
- Learned fusion can distinguish relevant knowledge from misleading associations.
- Stateful context remains accurate over hundreds or thousands of events.
- The complete local workflow remains practical on commodity hardware.

These questions are the purpose of the research program. They must not be treated as already solved.

## **48. Specification decisions and verification blockers**

The following decisions have been incorporated into this specification:

| Decision                               | Status                                  |
| -------------------------------------- | --------------------------------------- |
| Two independently shippable products   | Agreed                                  |
| UltraBERT as sole initial backbone     | Agreed, checkpoint verification pending |
| Air-gapped training and deployment     | Agreed                                  |
| Hugging Face public datasets           | Agreed                                  |
| Stateful context and recalculation     | Agreed                                  |
| One-hour automated release gate        | Agreed                                  |
| Weights as Code-inspired compiler      | Experimental proposal                   |
| SQLite and sparse-table implementation | Proposed engineering choice             |
| Question-conditioned candidate scoring | Proposed architecture                   |
| Exact benchmark thresholds             | Proposed, unvalidated                   |
| 500-example certification workload     | Proposed                                |
| 14-week roadmap                        | Indicative, unvalidated                 |

No model training, source-code implementation, hardware certification or competitive benchmark execution has been performed as part of writing this specification.

The exact UltraBERT checkpoint and current Clef and Jev model offerings require verification. The *Weights as Code* research must also be independently reproduced or adapted before its reported benefits can be attributed to JEV.

## **49. Definition of success**

## **JEV Suite success criteria**

**Competitive intelligence**

Approaches leading specialized decision models without customer-specific training.

**Superior specialization**

Demonstrates measurable advantages on selected proprietary tasks after local training.

**Editable intelligence**

Updates explicit knowledge without unnecessary neural retraining.

**Reliable memory**

Preserves facts, incorporates corrections and recalculates dependent decisions.

**Accessible engineering**

Trains, benchmarks and deploys on certified ordinary computers within the reference time budget.

**Enterprise trust**

Operates offline, produces reproducible evidence and knows when to abstain.

## **50. Product positioning**

**JEV Bench**

*Measure decisions, not promises.*

An independent benchmark platform for evaluating the quality, speed, cost and reliability of structured decision models.

**JEV Kit**

*Your data. Your decisions. Your hardware.*

An enterprise decision-model platform that learns locally, maintains editable knowledge and produces measurable, deployable intelligence.

**JEV Suite**

*More intelligence. Fewer parameters. Greater control.*

The long-term opportunity is not to build another small language model. It is to build an alternative to using large language models for every enterprise decision.

A small neural model that understands language. A programmable knowledge system that remembers. A deterministic engine that calculates. A benchmark that proves the entire system works.

That is the product.
# **Appendix A: Version 1.1 - Model improvement and competitive parity**

**Version:** 1.1\
**Date:** 4 December 2026\
**Status:** Proposed; supersedes the priorities in §48, not the text of Parts I-IV\
**Objective:** Move JEV Kit from a validated decision protocol to a genuinely competitive, general-purpose decision model that can be specialized on commodity hardware.

Everything above this appendix is version 1.0 and stays as written: it is the
document of record for what the products are. This appendix records what the first
real benchmark of a rival decision model changed about the plan - which is that the
plumbing works and the intelligence does not yet - and what the next development
cycles are for.

## **A.1 Assessment of current progress**

The benchmark has exposed exactly the kind of problem we wanted it to expose.

**The plumbing works. The intelligence does not yet.**

The implementation has demonstrated interoperability with the real Jev API, a
common request and response contract, and a shared evaluation pipeline. According
to the development report, 873 tests pass, 165 files are lint-clean, and 18 of 22
acceptance gates have passed.

However, the current JEV Kit implementation uses a hashing encoder and a
4,640-parameter linear classification head. UltraBERT has not been integrated.

We are effectively comparing a lexical classifier with a pretrained semantic
decision model.

### A.1.1 Current benchmark results

21 held-out messages, three balanced classes.

| Metric | Jev 1.14 | JEV Kit |
| ------ | -------- | ------- |
| Accuracy | 95.2% | 52.4% |
| Macro-F1 | 95.2% | 42.9% |
| Mean confidence | 89.3% | 98.4% |
| P95 latency | 1,169 ms (remote API) | 1.60 ms (local loopback) |

Results transcribed from the supplied development report. The latency comparison
includes different deployment and network conditions.

The most concerning result is not the 52.4% accuracy. It is the **98.4% mean
confidence at 52.4% accuracy.**

The current model is frequently wrong and almost certain that it is right.

| Problem | Evidence | Severity |
| ------- | -------- | -------- |
| Missing semantic backbone | UltraBERT integration blocked by JEV-002 | Critical |
| Class collapse | Zero GENERAL_SUPPORT predictions | Critical |
| Poor generalization | Training loss 0.015, held-out accuracy 52.4% | Critical |
| Miscalibration | ECE of 0.445 | Critical |
| Fixed-label architecture | Cannot answer unseen decision questions | Critical |
| Incomplete protocol capabilities | Jev supports `choice`, `noul`, `score`; JEV Kit does not fully support them | High |
| Insufficient evaluation data | Only 21 held-out examples | High |

**Do not spend the next development cycle optimizing inference latency.** The
current latency is attractive, but it belongs to a model that does not yet solve
the problem.

The next cycle should focus almost entirely on intelligence, generalization and
calibration.

## **A.2 Target improvement trajectory**

We should establish a sequence of measurable improvements rather than attempt to
close the entire quality gap in one training run.

### A.2.1 Macro-F1 improvement roadmap

| Stage | Macro-F1 | Basis |
| ----- | -------- | ----- |
| Current hashing classifier | 42.9% | measured |
| Semantic encoder baseline | 70% | proposed gate |
| General decision training | 85% | proposed gate |
| Competitive zero-shot model | 90% | proposed gate |
| Jev reference (current sample) | 95.2% | measured |
| Proprietary fine-tuning | 97% | proposed gate |

Intermediate and final targets are proposed, not measured or predicted results.
Future comparisons must use larger, frozen evaluation sets.

The objective is to get within five percentage points of Jev on unseen decision
tasks, then exceed its performance on selected enterprise-specific tasks after
local training.

# **Part I: Resolve the model architecture**

## **A.3 JEV-030: Unblock UltraBERT integration**

**Priority: P0 | Blocking**

The existing JEV-002 checkpoint verification must be completed before additional
model-specific engineering.

### A.3.1 Requirements

| ID | Requirement |
| -- | ----------- |
| 030.1 | Identify the exact UltraBERT repository and checkpoint |
| 030.2 | Verify model card, architecture and parameter count |
| 030.3 | Verify commercial use and redistribution rights |
| 030.4 | Pin checkpoint and tokenizer revisions |
| 030.5 | Record SHA-256 hashes of all model artifacts |
| 030.6 | Verify CPU inference |
| 030.7 | Verify Apple MPS training and inference |
| 030.8 | Verify CUDA and supported ROCm configurations |
| 030.9 | Verify gradient flow through the decision head |
| 030.10 | Measure actual memory and context-length constraints |

The implementation agent must not invent checkpoint identifiers, silently
substitute another backbone or report a hashing encoder as UltraBERT.

If the checkpoint cannot be verified, stop and produce a blocking technical report.

### A.3.2 Acceptance criteria

A real UltraBERT checkpoint loads locally, generates semantic representations,
supports gradient-based training and completes an offline inference test.

The existing hashing classifier remains available exclusively as a benchmark
baseline.

## **A.4 JEV-031: Replace fixed-label classification with question-conditioned inference**

**Priority: P0**

The current architecture learns a predetermined mapping:

$$f(x) \rightarrow \{c_1, c_2, \ldots, c_n\}$$

This makes the model dependent on labels it encountered during training.

Jev appears to operate more generally. It receives state, a question and a set of
possible decisions.

JEV Kit must instead learn:

$$f(s, q, c_i) \rightarrow z_i$$

Where:

- $s$ is the supplied state or context.
- $q$ is the decision question.
- $c_i$ is a candidate answer.
- $z_i$ is the candidate's compatibility score.

### A.4.1 Proposed architecture

One shared neural backbone, multiple decision capabilities. Exact protocol
semantics must be verified against the reference API.

### A.4.2 Candidate scoring

Each candidate is represented alongside its natural-language description.

```
[STATE]
My credit card has been stolen.

[QUESTION]
Which department should handle this request?

[CANDIDATE]
FRAUD: Unauthorized transactions, stolen cards
and suspected fraudulent activity.
```

The model produces a compatibility logit for each candidate.

For mutually exclusive choices:

$$P(c_i \mid s, q) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$

Here, $T$ is a temperature parameter estimated from validation data.

### A.4.3 Implementation requirements

The model must support variable numbers of candidate labels, natural-language
label descriptions, previously unseen labels, candidate batching, question
paraphrasing and candidate-order invariance.

A customer should not need to retrain the model simply because a new candidate
label is introduced.

### A.4.4 Acceptance tests

| Test | Expected result |
| ---- | --------------- |
| Unseen candidate names | Model returns a valid decision |
| Paraphrased question | Semantically consistent prediction |
| Reordered candidates | Equivalent probabilities within tolerance |
| Renamed labels with identical descriptions | Equivalent decision |
| Irrelevant candidate added | Correct decision remains stable |
| Ambiguous state | Low confidence or abstention |
| Unknown decision domain | No fixed-label rejection solely because labels are new |

## **A.5 JEV-032: Complete SystemOne protocol compatibility**

**Priority: P0**

The development report demonstrates that Jev can answer `choice`, `noul` and
`score` questions, whereas JEV Kit is currently limited to its trained task.

Protocol compatibility must extend beyond accepting the same JSON document.

| Capability | Current JEV Kit | Target |
| ---------- | --------------- | ------ |
| Choice | Fixed trained labels | Dynamic candidate selection |
| Noul | Incomplete | Reference-compatible semantics |
| Score | Incomplete | Reference-compatible scoring |
| Multiple questions | Verify | Supported |
| Unseen questions | Limited | Supported |
| Structured responses | Working subset | Full validated contract |
| Unsupported requests | HTTP 422 | Typed, documented errors |

The implementation agent must inspect the real SystemOne protocol specification
and capture authorized reference fixtures.

Do not infer the exact meaning or numerical range of `noul` or `score` from their
names.

### A.5.1 Deliverables

```
jev-contracts/
├── schemas/
│   ├── request.json
│   ├── response.json
│   ├── choice.json
│   ├── noul.json
│   └── score.json
└── fixtures/
    ├── reference/
    ├── valid/
    ├── invalid/
    └── edge_cases/
```

Every supported question type must have independently tested inference behavior,
not merely schema compatibility.

# **Part II: Build general decision intelligence**

## **A.6 JEV-033: Create a general decision training corpus**

**Priority: P0**

This is the most important new workstream.

UltraBERT is a pretrained language encoder. It does not automatically become a
competitive general-purpose decision model by attaching a randomly initialized
classification head.

We need to train a **general decision checkpoint** that ships with JEV Kit.

The enterprise then specializes this checkpoint using its own data.

### A.6.1 Public training dataset candidates

| Dataset | Approximate total size | Capability |
| ------- | ---------------------- | ---------- |
| MNLI | 433K | Entailment and contradiction |
| SNLI | 570K | Semantic relationship classification |
| ANLI | 160K+ | Difficult adversarial inference |
| QQP | 400K+ | Semantic equivalence |
| PAWS | 100K+ | Distinguishing lexical and semantic similarity |
| BoolQ | 16K | Contextual binary decisions |
| BANKING77 | 13K | Fine-grained intent |
| CLINC150 | 23K+ | Intent and out-of-scope rejection |
| MASSIVE | 1M+ | Multilingual intent and slot tasks |
| GoEmotions | 58K | Multi-label classification |
| ContractNLI | 607 contracts | Policy entailment |
| SWAG | 113K | Candidate selection |
| HellaSwag | 70K | Contextual candidate reasoning |
| ARC | 7.8K | Question-conditioned reasoning |
| RACE | 98K | Document-based decisions |
| SQuAD 2.0 | 150K+ | Answerability and abstention |

Sizes are approximate corpus totals, not approved training counts. Dataset
availability, revisions, licenses and official split boundaries require
verification.

### A.6.2 Training corpus construction

Do not concatenate every dataset indiscriminately.

Construct a balanced mixture of decision capabilities.

| Capability | Proposed weight |
| ---------- | --------------- |
| Entailment and semantic reasoning | 25% |
| Intent and classification | 20% |
| Question-conditioned decisions | 20% |
| Candidate ranking and selection | 15% |
| Abstention and ambiguity | 10% |
| Numerical and policy decisions | 10% |

Initial sampling weights, to be adjusted through validation experiments.

### A.6.3 Standardized training representation

Every source dataset must be transformed into a common decision format.

```json
{
  "id": "mnli_train_000001",
  "source": "mnli",
  "task_family": "entailment",
  "split": "train",
  "state": "The customer reported a stolen card.",
  "question": "Does the state indicate a security incident?",
  "candidates": [
    {"id": "yes", "description": "The statement is supported."},
    {"id": "no", "description": "The statement is contradicted."},
    {"id": "unknown", "description": "Insufficient information."}
  ],
  "target": "yes",
  "provenance": {
    "dataset_revision": "PINNED_REVISION",
    "original_example_id": "SOURCE_ID"
  }
}
```

This is an internal training representation, not a claim about the external
SystemOne request schema.

### A.6.4 Dataset transformation rules

Every dataset adapter must support candidate descriptions, question paraphrases,
hard-negative examples, variable candidate counts, label permutation and
reproducible transformations.

Avoid synthetic transformations that accidentally reveal the correct answer
through formatting or wording.

## **A.7 JEV-034: Train using progressive curriculum learning**

**Priority: P0**

Do not start with a million-example training job.

Train progressively and measure the marginal improvement per additional training
example.

| Stage | Training examples | Purpose |
| ----- | ----------------- | ------- |
| T0 | 0 | Raw encoder diagnostic |
| T1 | 5,000 | Verify semantic decision learning |
| T2 | 25,000 | Establish multi-task generalization |
| T3 | 100,000 | Improve unseen-task performance |
| T4 | 250,000 | Broader decision coverage |
| T5 | 500,000+ | Only if learning curves justify it |

Each stage must produce a checkpoint, validation report, hardware report and
comparison with the previous checkpoint.

### A.7.1 Training objectives

The initial multi-task loss should combine candidate classification, ranking,
abstention and supported numerical scoring.

$$L = \lambda_c L_{\text{choice}} + \lambda_r L_{\text{ranking}} + \lambda_a L_{\text{abstain}} + \lambda_s L_{\text{score}}$$

The exact losses for protocol-specific question types must follow verified
semantics.

### A.7.2 Initial hyperparameters

| Parameter | Starting configuration |
| --------- | ---------------------- |
| Optimizer | AdamW |
| Head learning rate | 0.0001 |
| Backbone adapter learning rate | 0.00002 |
| Effective batch size | 32 |
| Initial sequence length | 256 |
| Maximum epochs | 3 |
| Warmup | 5% |
| Weight decay | 0.01 |
| Gradient clipping | 1.0 |
| Early stopping | Validation quality |
| Seeds | 42, 123, 456 |

These are starting hypotheses. Tune on validation data, never the final test set.

### A.7.3 Separate the two training budgets

This distinction is essential.

| Training activity | Responsibility | Time budget |
| ----------------- | -------------- | ----------- |
| General decision checkpoint | JEV development team | Determined experimentally |
| Enterprise specialization | Customer | Under 60 minutes |
| Explicit knowledge updates | Customer | Seconds where practical |

The customer should not have to repeat the expensive general decision training.

We invest once in a capable foundation checkpoint. Customers benefit repeatedly
through lightweight local specialization.

## **A.8 JEV-035: Introduce teacher-student distillation**

**Priority: P1**

This could become the fastest route to competitive quality once the semantic
architecture works.

Use stronger decision models to teach UltraBERT how to distinguish between
plausible alternatives.

### A.8.1 Teacher candidates

| Teacher | Role |
| ------- | ---- |
| Jev 1.14 | Direct decision-model reference |
| Cloudflare Clef | Reference, subject to verified access |
| OpenAI models | Complex decision reasoning |
| Google Gemini models | Independent teacher |
| Deterministic rules | Exact supervision for computable decisions |
| Human-labelled examples | Ground truth |

Teacher outputs may only be used for training where the applicable terms
explicitly permit distillation or competing-model development.

If those rights are unavailable, use the model strictly for evaluation.

### A.8.2 Distillation workflow

```text
Public training example
        ↓
Authorized teacher inference
        ↓
Quality filter (malformed, contradictory, low-quality outputs rejected)
        ↓
Student training on candidate relationships
        ↓
Independent evaluation against human ground truth
```

Where teacher probabilities are available, use a combination of hard-label and
soft-target training.

$$L = (1 - \alpha) L_{\text{ground truth}} + \alpha T^2 D_{\text{KL}}(P_t \parallel P_s)$$

Teacher agreement is not ground truth. Human-labelled evaluation sets remain
authoritative.

### A.8.3 Illustrative teacher data cost

The supplied report estimates Jev inference at approximately $0.057 per 1,000
decisions for the tested workload.

| Input | Value |
| ----- | ----- |
| Training examples | 100,000 |
| Cost per 1,000 decisions | $0.057 |
| Teacher passes per example | 1 |
| Estimated teacher inference cost | **$5.70** |

Excludes student training, data preparation and human verification. Assumes the
reported unit cost scales linearly; actual pricing and training permissions must be
verified.

If authorized and economically viable, distillation could provide a relatively
inexpensive source of decision-specific supervision.

# **Part III: Fix confidence and generalization**

## **A.9 JEV-036: Calibration and abstention**

**Priority: P0**

The current expected calibration error of 0.445 is unacceptable for enterprise
decisions.

### A.9.1 Current confidence gap

| Measure | Value |
| ------- | ----- |
| Mean confidence | 98.4% |
| Actual accuracy | 52.4% |
| Aggregate confidence minus accuracy | **46 percentage points** |

This aggregate gap is distinct from the reported ECE of 0.445.

### A.9.2 Required calibration methods

Implement temperature scaling first. Evaluate vector scaling and isotonic
calibration only if the simpler method proves insufficient.

Add abstention based on maximum probability, top-two candidate margin, predictive
entropy, out-of-distribution detection and insufficient evidence.

Thresholds must be estimated on validation data.

### A.9.3 Calibration acceptance criteria

| Metric | Current | Target |
| ------ | ------- | ------ |
| ECE | 0.445 | ≤0.05 |
| Brier score | Not reported | Lower than uncalibrated model |
| Selective accuracy | Not reported | ≥95% at useful coverage |
| OOS detection | Not reported | ≥90% recall |
| Confidence under ambiguity | Unverified | Explicitly tested |

Calibration cannot repair an incompetent classifier. It prevents an incompetent
classifier from presenting its errors as certainty.

## **A.10 JEV-037: Prevent class collapse**

**Priority: P0**

The current classifier predicts no GENERAL_SUPPORT cases and routes 14 of 21
messages to PAYMENTS.

Implement mandatory diagnostics for predicted-class distributions, per-class
precision and recall, confusion matrices, class imbalance, hard negatives and
training-validation divergence.

### A.10.1 Automatic failure conditions

A benchmark must fail if a class with sufficient evaluation support receives zero
predictions, critical-class recall falls below its configured threshold, or
validation performance materially deteriorates while training loss improves.

The training harness must save the best validation checkpoint rather than simply
the final epoch.

# **Part IV: Upgrade JEV Bench**

## **A.11 JEV-038: Establish a statistically useful evaluation suite**

**Priority: P0**

Twenty-one examples are enough to expose a failure. They are not enough to
establish competitive superiority.

### A.11.1 Proposed benchmark expansion

| Suite | Evaluation examples | Purpose |
| ----- | ------------------- | ------- |
| Existing smoke test | 21 | Protocol regression |
| Enterprise intent | 500 | Domain classification |
| Unseen candidate decisions | 500 | Generalization |
| Entailment and policy | 500 | Contextual reasoning |
| Abstention and OOS | 500 | Reliability |
| Numerical decisions | 300 | Scoring and calculations |
| Streaming context | 200 sequences | Persistent memory |
| Adversarial decisions | 500 | Robustness |
| **Total** | **3,021** | Initial comprehensive suite |

The streaming sequences may contain multiple evaluation events each.

### A.11.2 Evaluation isolation

Maintain three separate partitions.

| Partition | Access |
| --------- | ------ |
| Training | Available to training pipeline |
| Development | Available for tuning |
| Certification | Hidden from training and tuning |

If BANKING77 contributes to general decision training, its test split can measure
held-out in-domain performance but cannot establish genuine unseen-task
generalization.

Reserve entire task families, label taxonomies and newly authored decision
problems for that purpose.

### A.11.3 Fair comparison rules

All models must receive equivalent state, questions and candidate descriptions.

Report remote end-to-end latency separately from local model execution latency.
Include cold starts, warm runs, concurrency, batch size, input length and candidate
count.

Use paired bootstrap confidence intervals and McNemar's test where appropriate.

Do not count repeated inference on the same example as additional independent test
data.

## **A.12 JEV-039: Expand the competitive model roster**

**Priority: P1**

The development report identifies Jev as the only directly available native
decision model on OpenRouter at the time of testing.

JEV Bench should distinguish native decision models from models adapted to perform
decisions.

| Competitor | Category | Integration |
| ---------- | -------- | ----------- |
| Jev 1.14 | Native decision model | Existing adapter |
| Clef | Specialized model | Verify direct access |
| OpenAI GPT family | Generative decision baseline | Structured-output adapter |
| Google Gemini family | Generative decision baseline | Structured-output adapter |
| GPT-OSS Safeguard | Specialized classification | Applicable security tasks |
| Llama Guard | Safety classification | Applicable safety tasks |
| SetFit | Few-shot classifier | Local benchmark |
| TF-IDF + logistic regression | Classical classifier | Local benchmark |
| Hashing classifier | Existing regression baseline | Existing implementation |
| JEV Kit UltraBERT | Candidate | New implementation |

Do not force every competitor into every task. Safety classifiers should be
evaluated on relevant safety decisions rather than arbitrary enterprise intent
classification.

### A.12.1 New benchmark reports

JEV Bench must produce separate reports for native protocol interoperability,
general decision quality, supervised specialization, calibration, inference
economics and hardware efficiency.

# **Part V: Make the small model more powerful**

## **A.13 JEV-040: Implement the Weights as Code research track**

**Priority: P1 Research**

Do not integrate programmable weights into the critical path until the semantic
decision model is functional.

Once that baseline exists, evaluate whether compiled knowledge can close the
remaining quality gap without increasing neural parameter count.

### A.13.1 Required experiments

| Experiment | Neural training | External knowledge |
| ---------- | --------------- | ------------------ |
| A | General decision checkpoint | None |
| B | Enterprise fine-tuning | None |
| C | General checkpoint | BM25 retrieval |
| D | General checkpoint | Semantic retrieval |
| E | General checkpoint | Compiled sparse tables |
| F | Enterprise fine-tuning | Compiled sparse tables |
| G | Enterprise fine-tuning | Sparse tables and editable overlay |

Compare each configuration on identical test sets and equivalent approved
knowledge.

### A.13.2 Promotion gates

The compiler should become a production feature only if it delivers a meaningful
quality improvement over conventional retrieval, reduces the number of required
labels, supports reliable fact updates and remains within the hardware and latency
budgets.

A more complicated architecture must earn its complexity.

## **A.14 JEV-041: Stateful decisions and recalculation**

**Priority: P1**

This remains a significant potential differentiator from stateless decision APIs.

Implement the state engine independently of the neural training pipeline.

### A.14.1 Required capabilities

| Capability | Acceptance test |
| ---------- | --------------- |
| Sliding-window context | Recover relevant facts from earlier windows |
| Typed fact extraction | Preserve values, units and provenance |
| Corrections | Supersede obsolete facts |
| Dependency tracking | Invalidate affected derived values |
| Deterministic calculation | Recompute without neural arithmetic |
| Persistent sessions | Recover after restart |
| Isolation | Prevent cross-session contamination |

Benchmark streams containing 10, 100 and 1,000 events, including corrections,
conflicting information and irrelevant distractors.

Measure whether decision quality deteriorates as the stream grows.

# **Part VI: Customer specialization**

## **A.15 JEV-042: Build a few-shot learning benchmark**

**Priority: P0**

Once the general decision checkpoint exists, the most valuable customer-facing
benchmark is how quickly the model learns a new domain.

Evaluate JEV Kit using progressively larger labelled datasets.

### A.15.1 Target enterprise learning curve

| Input | Value |
| ----- | ----- |
| Labelled examples | 50 |
| Hypothetical Macro-F1 | 90% |

Illustrative performance hypothesis, not measured results. The reference line comes
from the current 21-example test. It must be replaced with results on the same
enterprise evaluation set before drawing comparisons.

For each sample budget, record training duration, peak memory, Macro-F1, critical
recall, calibration and improvement over the unmodified checkpoint.

This gives customers an evidence-based answer to the question: how much data do I
need to label?

## **A.16 JEV-043: Automate enterprise specialization**

The existing 60-minute acceptance gate remains unchanged.

The customer workflow must use the pretrained general decision checkpoint and
perform only the necessary local adaptation.

```bash
jev quickstart \
  --data enterprise.csv \
  --offline \
  --budget-minutes 60 \
  --deploy
```

The proposed command must automatically validate data, establish baseline quality,
select a compatible fine-tuning configuration, train, calibrate, evaluate and
export.

If training does not improve the model, retain the original checkpoint and explain
why.

The customer should never be forced to deploy an inferior model simply because
training completed successfully.

# **Part VII: Engineering execution**

## **A.17 Proposed repository additions**

Preserve the existing working implementation and tests. Extend the repository
rather than rewrite it.

```
jev-kit/
├── backbone/
│   ├── ultrabert.py
│   ├── checkpoint_manifest.py
│   └── hardware_validation.py
├── decision_heads/
│   ├── choice.py
│   ├── noul.py
│   ├── score.py
│   └── candidate_encoder.py
├── training/
│   ├── curriculum.py
│   ├── multitask.py
│   ├── distillation.py
│   ├── hard_negatives.py
│   └── specialization.py
├── calibration/
│   ├── temperature.py
│   ├── abstention.py
│   └── diagnostics.py
├── compiler/
│   ├── sparse_tables.py
│   ├── fusion.py
│   └── overlay.py
└── state/
    ├── window.py
    ├── facts.py
    └── dependencies.py

jev-bench/
├── datasets/
│   ├── decision_corpus/
│   ├── unseen_tasks/
│   ├── few_shot/
│   └── streaming/
├── adapters/
│   ├── systemone.py
│   ├── structured_llm.py
│   └── classical.py
├── metrics/
│   ├── calibration.py
│   ├── selective_risk.py
│   ├── class_collapse.py
│   └── statistical_tests.py
└── reports/
    ├── learning_curve.py
    ├── comparison.py
    └── hardware.py
```

This is a proposed logical structure. The implementation agent should inspect
existing module boundaries before creating directories.

## **A.18 Development milestones**

| Milestone | Scope | Indicative time |
| --------- | ----- | --------------- |
| M0 | Resolve the backbone: verify UltraBERT and complete local training smoke tests | Days 1-3 |
| M1 | Semantic classifier: replace hashing features with real semantic representations, eliminate class collapse | Days 4-7 |
| M2 | General decision architecture: dynamic candidates and all verified protocol question types | Week 2 |
| M3 | General decision checkpoint: progressive multi-task training, publish learning curves | Weeks 3-4 |
| M4 | Competitive benchmarking: larger frozen suites against Jev and other applicable models | Week 5 |
| M5 | Enterprise specialization: few-shot learning and the one-hour offline release gate | Week 6 |
| M6 | Programmable knowledge: Weights as Code ablation experiments | Weeks 7-8 |
| M7 | Stateful intelligence: persistent memory, corrections, deterministic recalculation | Weeks 9-10 |

The timeline is indicative. General decision training may take longer depending on
checkpoint compatibility, available hardware and measured learning curves.

## **A.19 Release quality gates**

| # | Gate | Status |
| - | ---- | ------ |
| 1 | Existing 873-test baseline preserved or changes explicitly justified | 0/12 |
| 2 | UltraBERT checkpoint verified and pinned | |
| 3 | No class collapse on certification datasets | |
| 4 | Dynamic unseen candidate labels supported | |
| 5 | Choice, noul and score semantics verified | |
| 6 | General decision checkpoint trained and packaged | |
| 7 | Zero-shot Macro-F1 within 5 percentage points of reference on agreed tasks | |
| 8 | Calibration ECE at or below 0.05 | |
| 9 | Enterprise fine-tuning exceeds reference on designated tasks | |
| 10 | Three clean offline runs within 60 minutes | |
| 11 | Mac, Ubuntu, NVIDIA and supported AMD guides validated | |
| 12 | Independent JEV Bench and JEV Kit releases produced | |

Proposed release gates. Actual certification requires automated evidence, not
manually checked boxes.

## **A.20 Immediate instructions for the implementation agent**

The following can be handed directly to the coding agent as its next work package.

### Mission

Replace the existing hashing-based classifier with a verified UltraBERT-backed
semantic decision architecture. Preserve the working SystemOne protocol integration
and independent benchmark product.

### Execution order

1. Inspect the existing repository, JEV-002 checkpoint pin table, JEV-029
   implementation, acceptance tests and `docs/interop.md`.
2. Resolve and verify the exact UltraBERT checkpoint, licensing, tokenizer and
   architecture. Stop with a blocking report if verification fails.
3. Implement real semantic encoding and retain the hashing classifier only as a
   regression baseline.
4. Implement question-conditioned candidate scoring with variable and unseen
   labels.
5. Verify and implement the exact SystemOne semantics for choice, noul and score.
6. Build dataset adapters for MNLI, BANKING77, CLINC150, BoolQ and other approved
   datasets.
7. Create a normalized multi-task decision corpus with leakage-safe splits.
8. Train progressive checkpoints using 5K, 25K and 100K examples, continuing only
   when validation results justify additional training.
9. Implement temperature calibration, abstention and automatic class-collapse
   detection.
10. Expand JEV Bench with frozen, independently authored unseen-task evaluations.
11. Compare the new checkpoint with Jev 1.14 using identical decision documents.
12. Publish accuracy, Macro-F1, per-class recall, calibration, latency, memory and
    learning curves.
13. Validate enterprise specialization using 10, 50, 100, 250 and 500 labelled
    examples.
14. Preserve the automated one-hour offline customer acceptance gate.

### Constraints

- UltraBERT is the sole JEV Kit neural backbone.
- No silent substitution of model architectures.
- No fabricated benchmark results.
- No test-set contamination.
- No unauthorized teacher-model distillation.
- No proprietary data transmitted externally.
- No optimization of inference at the expense of decision quality.
- JEV Bench and JEV Kit remain independently shippable.
- Programmable knowledge remains experimental until ablation studies demonstrate
  its benefit.
- Preserve existing working tests and protocol interoperability.

### Required deliverables

- Verified model artifact manifest.
- Updated technical specification.
- Working semantic decision model.
- Reproducible training scripts.
- Dataset provenance manifests.
- Frozen benchmark suites.
- Before-and-after benchmark reports.
- Calibration and confusion-matrix reports.
- Hardware and training-time measurements.
- Updated acceptance-gate status.
- Documented blockers and failed experiments.

Do not mark a milestone complete without executable tests and reproducible
evidence.

## **A.21 What to prioritize above everything else**

Allocate the next development cycle approximately as follows:

| Work | Share |
| ---- | ----- |
| Semantic architecture and model training | 50% |
| Training data and benchmark quality | 25% |
| Calibration and generalization | 15% |
| Protocol completion and infrastructure | 10% |

Defer additional UI, inference optimization, model optionality and advanced
knowledge compilation until the semantic model demonstrates meaningful progress.

The biggest unresolved blocker is still the verified UltraBERT checkpoint. The
author of this appendix has not inspected the repository, independently verified
the checkpoint or executed the reported benchmarks. The proposed training budgets,
thresholds and timelines are engineering decisions to validate, not established
capabilities.

**The most valuable artifact we can create next is not another training toolkit.
It is a pretrained, general-purpose UltraBERT decision checkpoint.**

That checkpoint is what customers will specialize. JEV Bench is what will establish
its credibility. JEV Compiler is what may eventually allow it to exceed much larger
models without becoming one.
