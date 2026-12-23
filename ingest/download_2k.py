"""Download official Loghub 2k benchmark samples (HDFS_2k and BGL_2k) into data/raw/."""

from __future__ import annotations

import pathlib
import urllib.request

BASE = "https://raw.githubusercontent.com/logpai/loghub/master"
FILES = {
    "HDFS_2k.log": f"{BASE}/HDFS/HDFS_2k.log",
    "HDFS_2k.log_structured.csv": f"{BASE}/HDFS/HDFS_2k.log_structured.csv",
    "HDFS_2k.log_templates.csv": f"{BASE}/HDFS/HDFS_2k.log_templates.csv",
    "BGL_2k.log": f"{BASE}/BGL/BGL_2k.log",
    "BGL_2k.log_structured.csv": f"{BASE}/BGL/BGL_2k.log_structured.csv",
    "BGL_2k.log_templates.csv": f"{BASE}/BGL/BGL_2k.log_templates.csv",
}


def download_all(out_dir: str | pathlib.Path = "data/raw") -> None:
    dest = pathlib.Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        target = dest / name
        if target.exists() and target.stat().st_size > 0:
            print(f"[exists] {target}")
            continue
        print(f"[downloading] {url} -> {target}")
        urllib.request.urlretrieve(url, target)
        print(f"[done] {target} ({target.stat().st_size} bytes)")


if __name__ == "__main__":
    download_all()
