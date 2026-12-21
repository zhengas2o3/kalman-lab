"""Allow ``python -m kalman_lab`` as an alias for the ``kalman-lab`` CLI."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
