"""Unit tests for ViT model architecture."""
import torch
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.cnn import DrowsinessViT


class TestDrowsinessViT:
    def test_output_shape(self):
        model = DrowsinessViT(num_classes=2, pretrained=False)
        model.eval()
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 2)

    def test_softmax_sums_to_one(self):
        model = DrowsinessViT(num_classes=2, pretrained=False)
        model.eval()
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)
        assert abs(probs.sum().item() - 1.0) < 1e-5

    def test_single_class_output(self):
        model = DrowsinessViT(num_classes=3, pretrained=False)
        model.eval()
        x = torch.randn(4, 3, 224, 224)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (4, 3)
