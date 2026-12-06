# CUDA variant: not available

There is no `Dockerfile` here on purpose.

A CUDA image is only worth having if it accelerates something, and it would not.
The image installs nothing from PyPI - that is what makes the CPU variant reproducible
offline - so the UltraBERT backbone, whose checkpoint carries 151M parameters of
float32 weights, cannot run inside any of these images yet, on a CPU or on a GPU.
On top of that, no CUDA runtime has been verified for that backbone (JEV-030
030.8). An image with a CUDA base that then runs the CPU hashing encoder
promises an accelerator the process never touches, and the first person to notice
would be a customer reading `nvidia-smi` during a benchmark.

A Dockerfile that fails deep inside a build is also a poor answer, so the refusal
lives where the operator meets it - the builder:

```console
$ python3 scripts/build_container.py --product kit --variant cuda
error: the cuda variant of jevkit is not available: an image installs nothing from PyPI,
so the only neural backbone cannot run inside it today, and no CUDA runtime has been
verified for that backbone (JEV-030 030.8). A CUDA base that runs the CPU reference
encoder would be a tag, not a capability. Use --variant cpu.
```

This directory gains a Dockerfile when two things exist: published wheels the image
can install with `--no-index`, and a measured CUDA run of the pinned UltraBERT
checkpoint in `benchmarks/hardware/`. Until then `containers/cpu` is the only image
that exists, and it runs the reference encoder.
