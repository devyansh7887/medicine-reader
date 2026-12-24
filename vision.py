import os, time
from pathlib import Path
import torch
from transformers import VisionEncoderDecoderModel
import numpy as np
from PIL import Image


def load_encoder():
    torch.set_num_threads(min(6, torch.get_num_threads()))
    source = os.environ.get("TROCR_PATH", "microsoft/trocr-small-handwritten")
    model = VisionEncoderDecoderModel.from_pretrained(
        source,
        revision="b4648cfa171985a6745f37ddd637e98c0da958ac",
        use_safetensors=False,
    )
    return model.encoder.eval().to("cuda" if torch.cuda.is_available() else "cpu")


def pixels(p):
    with Image.open(p) as im:
        return (
            np.asarray(
                im.convert("L").resize((384, 384), Image.Resampling.BICUBIC),
                dtype=np.float32,
            )
            / 127.5
            - 1
        )


@torch.inference_mode()
def features(paths, encoder=None):
    if encoder is None:
        encoder = load_encoder()
    start = time.time()
    for i in range(0, len(paths), 8):
        x = torch.tensor(
            np.stack([pixels(p) for p in paths[i : i + 8]]), device=encoder.device
        )
        h = encoder(x[:, None].expand(-1, 3, -1, -1), output_hidden_states=True)
        out = []
        for j in (8, 11, 12):
            a = h.hidden_states[j][:, 2:].reshape(len(x), 24, 4, 6, -1).mean((1, 3))
            out.append(a.flatten(1))
        yield torch.cat(out, 1).cpu().numpy()
        if i % 160 == 0:
            print(i + len(x), round(time.time() - start, 2), flush=True)


if __name__ == "__main__":
    from split import records

    np.save("features.npy", np.concatenate(list(features([p for p, _ in records()]))))
