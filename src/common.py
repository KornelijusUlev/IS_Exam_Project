"""Shared constants, paths, configuration and logging helpers."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "train_test_network.csv"
ART = ROOT / "artifacts"          # intermediate files (clean data, splits, predictions)
TAB = ROOT / "reports" / "tables"
FIG = ROOT / "reports" / "figures"
for _p in (ART, TAB, FIG):
    _p.mkdir(parents=True, exist_ok=True)

# Expected file (checked by test D1)
EXPECTED_ROWS = 461_043
EXPECTED_SHA256 = "4c582e07e55364c96877cd2b9b9ec848d46c9597ca661641c6d7424831e459b7"

TARGET = "type"
CLASSES = ["normal", "backdoor", "ddos", "dos", "injection",
           "mitm", "password", "ransomware", "scanning", "xss"]
NORMAL = 0                                   # index of "normal" in CLASSES

IDENTIFIERS = ["ts", "src_ip", "dst_ip", "src_port", "dst_port"]
DROP_ALWAYS = ["label"]                      # label == (type != normal)
EXCLUDED = IDENTIFIERS + DROP_ALWAYS + [TARGET]

NUMERIC = ["duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts",
           "src_ip_bytes", "dst_pkts", "dst_ip_bytes", "dns_qclass", "dns_qtype",
           "dns_rcode", "http_request_body_len", "http_response_body_len",
           "http_status_code"]
# every other non-excluded column is categorical ("-" -> "missing")


def load_config(name: str | None = None) -> dict:
    name = name or os.environ.get("TONIOT_CONFIG", "fast")
    with open(ROOT / "configs" / f"{name}.json") as f:
        cfg = json.load(f)
    cfg["_name"] = name
    return cfg


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "uncommitted"


def environment() -> dict:
    import sklearn, xgboost, optuna, imblearn
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "numpy": np.__version__, "pandas": pd.__version__,
            "sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
            "optuna": optuna.__version__, "imblearn": imblearn.__version__,
            "commit": git_commit(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def save_json(obj, path: Path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
