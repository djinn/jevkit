# Jevkit / Jevkit Bench, CPU variant (SPECS.md §28).
#
# The context this image builds from is assembled by scripts/build_container.py:
#   packages/    the three source trees (no third-party dependencies exist)
#   models/      an exported model bundle, or empty
#   wheels/      an offline wheelhouse, or empty
#
# Nothing here reaches the network: there is no pip index, no apt repository and
# no download step. A runtime with zero dependencies is what makes that possible
# (SPECS.md §27, §30).

ARG BASE_IMAGE=python:3.13.5-slim-bookworm
FROM ${BASE_IMAGE}

ARG PRODUCT=kit
ARG JEVKIT_VERSION=1.0

LABEL org.opencontainers.image.title="Jevkit" \
      org.opencontainers.image.description="Structured decision engine: question-conditioned head, calibration, local API" \
      org.opencontainers.image.version="${JEVKIT_VERSION}" \
      org.opencontainers.image.licenses="MIT" \
      jevkit.product="${PRODUCT}" \
      jevkit.variant="cpu" \
      jevkit.gpu="none"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    JEVKIT_PRODUCT=${PRODUCT} \
    PYTHONPATH=/opt/jevkit/packages/jevkit-contracts/src:/opt/jevkit/packages/jevkit-bench/src:/opt/jevkit/packages/jevkit/src

COPY packages/ /opt/jevkit/packages/
COPY entrypoint.sh /opt/jevkit/entrypoint.sh

# An optional wheelhouse is installed without an index. With no wheels the image
# still works: the runtime imports only the standard library.
COPY wheels/ /opt/jevkit/wheels/
RUN if ls /opt/jevkit/wheels/*.whl >/dev/null 2>&1; then \
        python3 -m pip install --no-index --find-links /opt/jevkit/wheels --no-cache-dir jevkit jevkit-bench ; \
    else \
        echo "no wheelhouse in the context; running from the copied source trees" ; \
    fi \
 && rm -rf /opt/jevkit/wheels \
 && chmod 0555 /opt/jevkit/entrypoint.sh

COPY models/ /srv/jevkit/models/

# Non-root, fixed uid/gid: a mounted project directory can be made writable by
# 10001 without opening it to everybody.
RUN groupadd --gid 10001 jevkit \
 && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /srv/jevkit --shell /usr/sbin/nologin jevkit \
 && mkdir -p /srv/jevkit/project /srv/jevkit/sessions \
 && chown -R 10001:10001 /srv/jevkit

USER 10001:10001
WORKDIR /srv/jevkit/project

# cpu: 2 cores, 2 GB RAM, 1 GB disk (containers/README.md). The healthcheck asks
# the product itself rather than a TCP port, so it fails when the CLI is broken.
HEALTHCHECK --interval=30s --timeout=15s --start-period=10s --retries=3 \
    CMD ["python3", "/opt/jevkit/entrypoint.sh", "doctor", "--json"]

ENTRYPOINT ["/opt/jevkit/entrypoint.sh"]
CMD ["--help"]
