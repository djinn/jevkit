# Container distribution (SPECS.md §28)

Three variants and two products, as the specification proposes:

| Image | Built? | What it runs |
| ----- | ------ | ------------ |
| `jevkit:1.0-cpu` | yes | the CLI, the REST API and the reference encoder |
| `jevkit-bench:1.0-cpu` | yes | the benchmark CLI; imports Bench only |
| `jevkit:1.0-cuda`, `jevkit-bench:1.0-cuda` | no - no Dockerfile, see [cuda/README.md](cuda/README.md) | blocked on JEV-002 |
| `jevkit:1.0-rocm`, `jevkit-bench:1.0-rocm` | no - no Dockerfile, see [rocm/README.md](rocm/README.md) | blocked on JEV-002 |

## Why the GPU variants refuse to build

A CUDA or ROCm image is only worth having if it accelerates something. Today it
would not: the runtime is standard library only, the reference encoder is a hashed
n-gram model that runs on the CPU, and the UltraBERT backbone has no pinned
checkpoint or pinned runtime (JEV-002). An image that carries a CUDA base and then
runs the reference encoder is worse than no image, because the name promises an
accelerator the process never touches.

So those two directories contain a README and no Dockerfile, and the builder
refuses the variant with that sentence. A Dockerfile that fails deep inside a build
is a worse answer than a directory that explains itself, and a mislabelled image is
worse than both.

Apple MPS is **not** available in a Linux container, and nothing here claims
otherwise. MPS training uses the native macOS runtime. Docker on macOS runs Linux
containers without MPS.

## Building the CPU image

The image installs from a context assembled by `scripts/build_container.py`, which
copies the three package source trees and, when given `--bundle`, the verified
offline bundle's `models/` and `wheels/`:

```console
$ python3 scripts/build_container.py --product kit --bundle ./jevkit-bundle-1.0 --tag jevkit:1.0-cpu
verified bundle 6 model files, 0 wheels (unsigned)
assembled context /home/me/jevkit/build/container-kit-cpu (packages: jevkit-contracts, jevkit-bench, jevkit; models: 6 files; wheels: 0 files)
docker build -f containers/cpu/Dockerfile --build-arg PRODUCT=kit --build-arg JEVKIT_VERSION=1.0 -t jevkit:1.0-cpu /home/me/jevkit/build/container-kit-cpu
```

The runtime has no third-party dependencies (§30), so the image needs no network
at build time: everything it imports is copied in and put on `PYTHONPATH`. There
is no `pip install` step to reach PyPI, and no `apt-get` step either.

Properties of the image, each asserted by `tests/unit/kit/test_containers.py`:

* a pinned base image, not `:latest`;
* a non-root user (uid 10001) and a writable home for sessions and artefacts;
* `--no-index` if a wheelhouse is present, so a wheel cannot be silently fetched;
* documented resource requirements (below);
* an entrypoint that dispatches on `JEVKIT_PRODUCT=kit|bench` and exits 2 on
  anything else, so a mis-tagged image fails loudly instead of running the wrong
  product;
* a bench image that carries no Kit sources, because Bench must not import Kit at
  runtime (§40).

## Resource requirements

Not measured on certified hardware (§25 profiles are proposals), so these are the
builder's minimums rather than a certification:

| Variant | CPU | RAM | Disk |
| ------- | --- | --- | ---- |
| `jevkit` CPU | 2 cores | 2 GB | 1 GB |
| `jevkit-bench` CPU | 1 core | 1 GB | 1 GB plus dataset |

`jevkit doctor` inside the container reports the same three status words as anywhere
else: `READY`, `READY_WITH_NOTES`, `NOT_READY`.

## Running

```console
$ docker run --rm -v "$PWD:/srv/jevkit/project" -w /srv/jevkit/project jevkit:1.0-cpu doctor
$ docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD:/srv/jevkit/project" \
    jevkit:1.0-cpu serve --model ./dist --host 127.0.0.1 --port 8080
```

The API refuses a non-loopback bind without a bearer token, exactly as it does
outside a container; publishing `-p 0.0.0.0:8080` does not change that.
