"""``python -m jevkit.cli`` - the same entry point as the ``jevkit`` console script."""

from __future__ import annotations

import sys

from .main import main

if __name__ == "__main__":
    sys.exit(main())
