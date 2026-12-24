"""Package the frozen encoder without the decoder or unused random pooler."""

from pathlib import Path
from transformers import DeiTModel
from vision import load_encoder

if __name__ == "__main__":
    src = load_encoder().cpu()
    model = DeiTModel(src.config, add_pooling_layer=False)
    model.load_state_dict(
        {k: v for k, v in src.state_dict().items() if not k.startswith("pooler.")}
    )
    model.save_pretrained(Path("encoder"), safe_serialization=True)
