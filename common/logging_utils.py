import json
import time
from pathlib import Path
from typing import Any, Dict, Union


class MetricsLogger:
    """Accumulates per-epoch metrics plus arbitrary summary keys, writing JSON after every update
    so Part C can reload numbers from outputs/metrics/ without retraining anything."""

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self.data: Dict[str, Any] = {"epochs": []}

    def log_epoch(self, **kwargs: Any) -> None:
        self.data["epochs"].append(kwargs)
        self.save()

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self.data, f, indent=2)

    @staticmethod
    def load(path: Union[str, Path]) -> Dict[str, Any]:
        with open(path) as f:
            return json.load(f)


class Timer:
    def __enter__(self) -> "Timer":
        self._start = time.time()
        self.elapsed = None
        return self

    def __exit__(self, *exc_info) -> None:
        self.elapsed = time.time() - self._start
