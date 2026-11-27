"""Run Shoal with python -m shoal and preserve command-line helpers."""

from .cli import _drain, main, read_box, read_index


if __name__ == "__main__":
    raise SystemExit(main())
