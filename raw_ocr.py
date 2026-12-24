"""Unconstrained greedy handwriting baseline on the validation fold."""

import csv, os, time
import numpy as np
import torch
from transformers import XLMRobertaTokenizer, VisionEncoderDecoderModel
from vision import pixels
from split import records

torch.set_num_threads(3)
source = os.environ.get("TROCR_PATH", "microsoft/trocr-small-handwritten")
opts = dict(revision="b4648cfa171985a6745f37ddd637e98c0da958ac")
tokenizer = XLMRobertaTokenizer.from_pretrained(source, **opts)
model = VisionEncoderDecoderModel.from_pretrained(
    source, use_safetensors=False, **opts
).eval()
if torch.cuda.is_available():
    model.cuda()
with open("split.csv") as f:
    paths = [p for (p, _), r in zip(records(), csv.DictReader(f)) if r["fold"] == "val"]
with open("ocr.csv", "w") as f, torch.inference_mode():
    w = csv.writer(f)
    w.writerow(["filename", "prediction"])
    start = time.time()
    for i in range(0, len(paths), 8):
        batch = paths[i : i + 8]
        x = torch.tensor(np.stack([pixels(p) for p in batch]), device=model.device)
        ids = model.generate(
            pixel_values=x[:, None].expand(-1, 3, -1, -1),
            max_new_tokens=24,
            num_beams=1,
            decoder_start_token_id=2,
            use_cache=True,
        )
        words = tokenizer.batch_decode(ids, skip_special_tokens=True)
        w.writerows((p.name, s.strip()) for p, s in zip(batch, words))
        f.flush()
        if i % 80 == 0:
            print(i, words, round(time.time() - start, 2), flush=True)
