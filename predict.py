"""Offline handwritten medicine reader. python predict.py --help"""

import argparse
import tempfile
from weights_io import prepare
import csv
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from model import canonical, transform, recognize, decide
from reward import REVIEW, key

HERE = Path(__file__).resolve().parent
EXTENSIONS = {".jpeg", ".jpg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def lexicon(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        raise ValueError("Lexicon is empty")
    sep = "\t" if "\t" in lines[0] else ","
    rows = list(csv.reader(lines, delimiter=sep))
    labels = {
        "name",
        "medicine",
        "medicine_name",
        "drug",
        "drug_name",
        "text",
        "label",
        "prediction",
        "medicinename",
        "drugname",
    }
    cols = [j for j, col in enumerate(rows[0]) if key(col).replace(" ", "_") in labels]
    if cols:
        rows = rows[1:]
        j = cols[0]
    elif all(len(r) == 1 for r in rows):
        j = 0
    else:
        raise ValueError("Use one name per line or a CSV with a medicine_name column")
    words = [r[j].strip() for r in rows if len(r) > j and r[j].strip()]
    if not words:
        raise ValueError("No entries in lexicon")
    if REVIEW in words:
        raise ValueError("Reserved review token in lexicon")
    return canonical(words)


def encode(paths, view, location=HERE):
    if view in ("fusion", "trocr"):
        import torch
        from transformers import DeiTModel
        from vision import features

        torch.set_num_threads(min(6, torch.get_num_threads()))
        encoder = DeiTModel.from_pretrained(
            location / "encoder",
            local_files_only=True,
            add_pooling_layer=False,
            use_safetensors=True,
        ).eval()
        if torch.cuda.is_available():
            encoder.cuda()
        z = np.concatenate(list(features(paths, encoder)))
        if view == "trocr":
            return z
    from hog import extract

    h = np.stack([extract(p) for p in paths])
    return h if view == "hog" else np.hstack([z, h])


def infer(x, model, forms):
    out = []
    for start in range(0, len(x), 128):
        query = transform(x[start : start + 128], model["center"])
        c, s, _ = recognize(model, query)
        out.extend(decide(c, s, model, forms, str(model["mode"])))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("images", "lexicon", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    forms = lexicon(args.lexicon)
    paths = sorted(
        p
        for p in args.images.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )
    if not paths:
        parser.error("No supported images found")
    with tempfile.TemporaryDirectory() as folder:
        location = prepare(HERE, Path(folder))
        with np.load(location / "reader.npz", allow_pickle=False) as f:
            model = dict(f)
        if not any(key(a) in forms for a in model["classes"]):
            raise ValueError(
                "No overlap between supplied lexicon and learned vocabulary"
            )
        predictions = infer(encode(paths, str(model["view"]), location), model, forms)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "prediction"])
        w.writerows((p.name, a) for p, a in zip(paths, predictions, strict=True))
    print(
        f"{len(paths)} images, {predictions.count(REVIEW)} flagged for review",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
