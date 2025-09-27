import os
from dataclasses import dataclass


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, os.pardir))


def ensure_dirs():
    for path in [
        os.path.join(ROOT, "data", "raw"),
        os.path.join(ROOT, "data", "processed"),
        os.path.join(ROOT, "artifacts"),
        os.path.join(ROOT, "runs"),
        os.path.join(ROOT, "configs"),
        os.path.join(ROOT, "app"),
    ]:
        os.makedirs(path, exist_ok=True)


@dataclass
class Paths:
    data_raw: str = os.path.join(ROOT, "data", "raw")
    data_processed: str = os.path.join(ROOT, "data", "processed")
    artifacts: str = os.path.join(ROOT, "artifacts")
    runs: str = os.path.join(ROOT, "runs")
    configs: str = os.path.join(ROOT, "configs")
    app: str = os.path.join(ROOT, "app")


PATHS = Paths()
ensure_dirs()


