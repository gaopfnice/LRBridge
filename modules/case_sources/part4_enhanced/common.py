from pathlib import Path
import hashlib
import json
import pandas as pd
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

CFG = yaml.safe_load(
    (ROOT / "config/protocol.yaml").read_text()
)


def read(path):
    path = Path(path)
    return pd.read_csv(
        path,
        sep="\t" if ".tsv" in path.name else ","
    )


def save(df, path):
    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    df.to_csv(
        path,
        sep="\t",
        index=False,
        na_rep="NA"
    )


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(
            lambda: f.read(1024**2), b""
        ):
            h.update(b)
    return h.hexdigest()


def stable_seed(*items):
    b = "|".join(
        map(str, items)
    ).encode()
    return int(
        hashlib.sha256(b).hexdigest()[:8],
        16
    )


def effect(t, n):
    t = np.asarray(t, dtype=float)
    n = np.asarray(n, dtype=float)
    den = t + n
    return np.divide(
        t - n,
        den,
        out=np.full_like(den, np.nan),
        where=(
            np.isfinite(t)
            & np.isfinite(n)
            & (den > 0)
        )
    )


def jaccard(a, b):
    return (
        len(a & b) / len(a | b)
        if a | b else np.nan
    )


def write_json(obj, path):
    Path(path).write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=str
        )
    )
