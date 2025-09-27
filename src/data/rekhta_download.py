import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from src.config import PATHS


REPO_URL = "https://github.com/amir9ume/urdu_ghazals_rekhta.git"


def clone_or_update_repo(target_dir: Optional[str] = None) -> str:
    raw_dir = target_dir or os.path.join(PATHS.data_raw, "rekhta")
    os.makedirs(PATHS.data_raw, exist_ok=True)

    if os.path.isdir(raw_dir) and os.path.isdir(os.path.join(raw_dir, ".git")):
        try:
            subprocess.run(["git", "-C", raw_dir, "pull", "--ff-only"], check=True)
        except Exception:
            pass
        return raw_dir

    tmp_dir = os.path.join(PATHS.data_raw, "_tmp_rekhta_clone")
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)

    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, tmp_dir], check=True)
    if os.path.exists(raw_dir):
        shutil.rmtree(raw_dir, ignore_errors=True)
    shutil.move(tmp_dir, raw_dir)
    return raw_dir


def main():
    target = clone_or_update_repo()
    print(f"Rekhta dataset cloned/updated at: {target}")


if __name__ == "__main__":
    main()


