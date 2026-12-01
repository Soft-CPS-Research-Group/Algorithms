"""Keep native solver and library logs off the worker's JSON-lines connection."""

import json
import os
import sys
from contextlib import contextmanager


@contextmanager
def replies():
    # Native solvers can write directly to fd 1, bypassing redirect_stdout.
    sys.stdout.flush()
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as protocol:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

        def send(value):
            print(
                json.dumps(value, allow_nan=False, separators=(",", ":")), file=protocol, flush=True
            )

        yield send
