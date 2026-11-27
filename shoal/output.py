"""Safe text output for pose and score files."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def open_output(path, *, overwrite, newline=None):
    """Create a file exclusively or replace it once an overwrite has finished.

    Exclusive mode removes an incomplete file if writing fails. Overwrite mode
    writes a sibling temporary file so a failure preserves the previous result.
    """
    path = Path(path)
    if not overwrite:
        stream = path.open("x", encoding="utf-8", newline=newline)
        try:
            with stream:
                yield stream
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return

    stream = NamedTemporaryFile(mode="w", encoding="utf-8", newline=newline,
                                dir=path.parent, prefix=".shoal-", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            yield stream
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
