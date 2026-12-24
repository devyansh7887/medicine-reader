"""Assemble the distributed checkpoint in a temporary directory, once per run."""

import hashlib
import shutil
from pathlib import Path


def prepare(root, tmp):
    if (root / "reader.npz").is_file() and (
        root / "encoder/model.safetensors"
    ).is_file():
        return root
    sums = {
        p: h
        for h, p in (
            line.split() for line in (root / "SHA256SUMS").read_text().splitlines()
        )
    }
    (tmp / "encoder").mkdir()
    shutil.copyfile(root / "encoder/config.json", tmp / "encoder/config.json")
    for prefix, dest in (
        ("reader", "reader.npz"),
        ("encoder", "encoder/model.safetensors"),
    ):
        with (tmp / dest).open("wb") as out:
            for piece in sorted((root / "weights").glob(prefix + "-*")):
                with piece.open("rb") as src:
                    shutil.copyfileobj(src, out)
    for name, expected in sums.items():
        with (tmp / name).open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != expected:
                raise ValueError(f"Missing or corrupted checkpoint parts for {name}")
    return tmp
