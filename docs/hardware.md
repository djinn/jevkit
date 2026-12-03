# Hardware

`jevkit doctor` answers three questions: can this machine run the product, what will
it be slow at, and what is it not able to tell.

## What the diagnostics report

```
jevkit doctor            # human-readable
jevkit doctor --json     # same numbers, for a fleet inventory
```

The report covers platform, Python, RAM, accelerator, dtype, estimated memory,
storage, offline dependency availability and the backbone inventory. Three of
those deserve explanation.

**RAM.** Read from the operating system (`sysconf` with a `/proc/meminfo`
fallback). If neither is readable the field says `unknown`; it never guesses.

**Accelerator.** `torch` is imported only when `find_spec` says it is installed,
so "no GPU present" and "no runtime installed" are reported as different facts:

```
Accelerator: CPU
Accelerator detail: torch is not installed
```

**Estimated memory.** Stays `Pending workload analysis (jevkit train reports
measured peak RSS)` until training has actually measured something. There is no
formula that turns a model size into a peak-RSS figure honestly; a wrong estimate
is what makes an operator size a machine wrongly.

## Reference profiles (SPECS.md §25)

| Profile | Configuration | State |
| ------- | ------------- | ----- |
| Minimum laptop | 16 GB RAM, CPU-only | proposed, not certified |
| Apple laptop | Apple Silicon, 16 GB unified memory | proposed, not certified |
| Desktop | 32 GB RAM, modern multicore CPU | proposed, not certified |
| NVIDIA workstation | supported GPU, 8 GB+ VRAM | proposed, not certified |
| AMD workstation | supported ROCm GPU, 8 GB+ VRAM | proposed, not certified |
| Enterprise server | 64 GB RAM or greater | proposed, not certified |

"Proposed" is the accurate word: no profile has a signed run report behind it.
The acceptance harness reports the machine it ran on so a reader can tell which
profile a result came from.

Apple Silicon uses the native macOS runtime. A Linux container on a Mac does not
have MPS, and this product does not claim it does.

## Training profiles

`--profile` selects budgets, not hardware:

| Profile | Examples | Epochs | Learning rate | Patience | Budget |
| ------- | -------- | ------ | ------------- | -------- | ------ |
| quickstart | 50-500 | 3 | 0.75 | 2 | 30 min |
| standard | 500-10,000 | 4 | 0.50 | 2 | 120 min |
| advanced | >10,000 | 5 | 0.35 | 3 | 480 min |

If your dataset does not fit the profile you named, the run continues and the
report says so - refusing would leave a customer with no pipeline at all:

```
42 training examples do not fit the 'quickstart' profile (50-500 examples);
no shipped profile covers this dataset size
```

## What is not measured

* **Energy per decision.** The field exists and is `null`. Nothing measures it;
  a plausible number would be worse than an empty one.
* **GPU latency.** The scorecard prints the target and `not measured` when the run
  used a CPU. It does not substitute a CPU number for the GPU row.
* **Certified memory.** Training reports its own peak RSS; the diagnostics do not
  predict it.

## When the machine is not ready

The status is one of three words:

* `READY` - nothing in the way.
* `READY_WITH_NOTES` - the product runs, with a caveat worth reading. A 12 GB
  machine, or a machine with no accelerator, lands here; so does every CPU-only
  laptop, because the 200 ms CPU P95 target is the harder one.
* `NOT_READY` - a blocker: Python older than the floor, less than 8 GB of RAM, or
  less than the minimum free disk. `jevkit quickstart` stops at step 1 and reports
  which requirement failed.

`jevkit doctor` exits non-zero only for `NOT_READY`. A machine that is merely slow
still runs: a slow answer is a measurement, a crashed one is not.
