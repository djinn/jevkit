# JEV Kit / JEV Bench, CPU variant (SPECS.md §28).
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
ARG JEV_VERSION=1.0

LABEL org.opencontainers.image.title="JEV" \
      org.opencontainers.image.description="Structured decision engine: question-conditioned head, calibration, local API" \
      org.opencontainers.image.version="${JEV_VERSION}" \
      org.opencontainers.image.licenses="MIT" \
      jev.product="${PRODUCT}" \
      jev.variant="cpu" \
      jev.gpu="none"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    JEV_PRODUCT=${PRODUCT} \
    PYTHONPATH=/opt/jev/packages/jev-contracts/src:/opt/jev/packages/jev-bench/src:/opt/jev/packages/jev-kit/src

COPY packages/ /opt/jev/packages/
COPY entrypoint.sh /opt/jev/entrypoint.sh

# An optional wheelhouse is installed without an index. With no wheels the image
# still works: the runtime imports only the standard library.
COPY wheels/ /opt/jev/wheels/
RUN if ls /opt/jev/wheels/*.whl >/dev/null 2>&1; then \
        python3 -m pip install --no-index --find-links /opt/jev/wheels --no-cache-dir jev-kit jev-bench ; \
    else \
        echo "no wheelhouse in the context; running from the copied source trees" ; \
    fi \
 && rm -rf /opt/jev/wheels \
 && chmod 0555 /opt/jev/entrypoint.sh

COPY models/ /srv/jev/models/

# Non-root, fixed uid/gid: a mounted project directory can be made writable by
# 10001 without opening it to everybody.
RUN groupadd --gid 10001 jev \
 && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /srv/jev --shell /usr/sbin/nologin jev \
 && mkdir -p /srv/jev/project /srv/jev/sessions \
 && chown -R 10001:10001 /srv/jev

USER 10001:10001
WORKDIR /srv/jev/project

# cpu: 2 cores, 2 GB RAM, 1 GB disk (containers/README.md). The healthcheck asks
# the product itself rather than a TCP port, so it fails when the CLI is broken.
HEALTHCHECK --interval=30s --timeout=15s --start-period=10s --retries=3 \
    CMD ["python3", "/opt/jev/entrypoint.sh", "doctor", "--json"]

ENTRYPOINT ["/opt/jev/entrypoint.sh"]
CMD ["--help"]
