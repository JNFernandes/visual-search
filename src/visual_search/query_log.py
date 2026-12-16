"""The query log: one JSON line per search, appended by the API, read by monitoring.

JSON lines (one object per line) can be appended safely and read with pandas. In
production this would go to a database or a stream; a file keeps it visible.
"""

import json
import threading
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd


class QueryLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, vector=None, **fields) -> None:
        row = {"timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"), **fields}
        if vector is not None:
            row["vector"] = [round(float(x), 5) for x in np.asarray(vector)]
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")


def read_log(path: Path, last: int | None = None) -> pd.DataFrame:
    """The logged queries (the last `last` per endpoint), oldest first."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    log = pd.read_json(path, lines=True)
    if last:
        log = log.groupby("endpoint", group_keys=False).tail(last)
    return log.sort_values("timestamp", ignore_index=True)