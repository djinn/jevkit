#!/bin/sh
# Entrypoint for the JEV container images.
#
# One image can hold both products because both are pure-Python and dependency
# free, but it must never run the wrong one: JEV Bench measures models and JEV Kit
# serves them, and a mis-tagged image that silently served instead of benchmarked
# would be a confusing failure. JEV_PRODUCT selects the entry point; anything else
# is a usage error.
set -eu

case "${JEV_PRODUCT:-kit}" in
    kit)
        exec python3 -m jev_kit.cli "$@"
        ;;
    bench)
        exec python3 -c 'import sys; from jev_bench.cli import main; raise SystemExit(main())' "$@"
        ;;
    *)
        echo "unknown JEV_PRODUCT '${JEV_PRODUCT}': expected 'kit' or 'bench'" >&2
        exit 2
        ;;
esac
