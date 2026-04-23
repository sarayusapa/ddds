"""Vision Transformer classifier for driver drowsiness detection."""
import torch
import torch.nn as nn
from transformers import ViTForImageClassification, ViTConfig

from config import VIT_MODEL_NAME, NUM_CLASSES

# ViT-base-patch16-224 default config values (used when pretrained=False to avoid network access)
_VIT_DEFAULTS = dict(
    image_size=224,
    patch_size=16,
    hidden_size=768,
    num_hidden_layers=12,
    num_attention_heads=12,
    intermediate_size=3072,
)


class DrowsinessViT(nn.Module):
    """ViT-base-patch16-224 fine-tuned for binary drowsiness classification."""

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True):
        super().__init__()
        if pretrained:
            self.vit = ViTForImageClassification.from_pretrained(
                VIT_MODEL_NAME,
                num_labels=num_classes,
                ignore_mismatched_sizes=True,
            )
        else:
            config = ViTConfig(**_VIT_DEFAULTS, num_labels=num_classes)
            self.vit = ViTForImageClassification(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.vit(pixel_values=x).logits


def load_model(path: str, num_classes: int = NUM_CLASSES, device: str = "cpu") -> DrowsinessViT:
    model = DrowsinessViT(num_classes=num_classes, pretrained=False)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model.to(device)
