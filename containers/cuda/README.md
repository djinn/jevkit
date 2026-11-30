# CUDA variant: not available

There is no `Dockerfile` here on purpose.

A CUDA image is only worth having if it accelerates something, and it would not:
the runtime is standard library only, the reference encoder is a hashed n-gram
model that runs on the CPU, and the UltraBERT backbone has no pinned checkpoint and
no pinned CUDA runtime (JEV-002). An image with a CUDA base that then runs the CPU
encoder promises an accelerator the process never touches, and the first person to
notice would be a customer reading `nvidia-smi` during a benchmark.

A Dockerfile that fails deep inside a build is also a poor answer, so the refusal
lives where the operator meets it - the builder:

```console
$ python3 scripts/build_container.py --product kit --variant cuda
error: the cuda variant of jev-kit is not available: the UltraBERT backbone has no pinned
checkpoint or CUDA runtime (JEV-002), and nothing in this repository would use the
GPU today. Use --variant cpu.
```

When JEV-002 lands this directory gains a Dockerfile pinned to a runtime and a
checkpoint, plus a run in `benchmarks/hardware/` that shows the difference between
the variants. Until then `containers/cpu` is the only image that exists.
