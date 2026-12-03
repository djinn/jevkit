#!/bin/sh
# Entrypoint for the Jevkit container images.
#
# One image can hold both products because both are pure-Python and dependency
# free, but it must never run the wrong one: Jevkit Bench measures models and Jevkit
# serves them, and a mis-tagged image that silently served instead of benchmarked
# would be a confusing failure. JEVKIT_PRODUCT selects the entry point; anything else
# is a usage error.
set -eu

case "${JEVKIT_PRODUCT:-kit}" in
    kit)
        exec python3 -m jevkit.cli "$@"
        ;;
    bench)
        exec python3 -c 'import sys; from jevkit_bench.cli import main; raise SystemExit(main())' "$@"
        ;;
    *)
        echo "unknown JEVKIT_PRODUCT '${JEVKIT_PRODUCT}': expected 'kit' or 'bench'" >&2
        exit 2
        ;;
esac
