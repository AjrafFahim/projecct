import torch
import pytest
from torch import nn

from pulmoai_research.data import FINDINGS
from pulmoai_research.models import create_model
from pulmoai_research.inference import load_checkpoint, predict_image


@pytest.mark.parametrize("name", ["densenet121", "resnet50", "efficientnet_b0"])
def test_architectures_have_six_outputs(name):
    model = create_model(name, pretrained=False, num_labels=len(FINDINGS))
    model.eval()
    with torch.inference_mode():
        output = model(torch.zeros(1, 3, 224, 224))
    assert tuple(output.shape) == (1, len(FINDINGS))


def test_bce_with_logits_loss_is_finite():
    loss = nn.BCEWithLogitsLoss()(torch.zeros(2, len(FINDINGS)), torch.zeros(2, len(FINDINGS)))
    assert torch.isfinite(loss)


def test_checkpoint_loads_into_model(tmp_path):
    path = tmp_path / "checkpoint.pt"
    model = create_model("densenet121", pretrained=False, num_labels=len(FINDINGS))
    torch.save({"model": model.state_dict(), "model_name": "densenet121", "findings": list(FINDINGS), "config": {}}, path)
    loaded, device, payload = load_checkpoint(path, device="cpu")
    assert device.type == "cpu"
    assert payload["model_name"] == "densenet121"
    with torch.inference_mode():
        assert tuple(loaded(torch.zeros(1, 3, 224, 224)).shape) == (1, len(FINDINGS))


def test_invalid_image_is_rejected_before_inference(tmp_path):
    class DummyModel(nn.Module):
        def forward(self, value):
            return value.new_zeros((value.shape[0], len(FINDINGS)))

    path = tmp_path / "not-an-image.png"
    path.write_bytes(b"invalid image bytes")
    with pytest.raises(ValueError, match="corrupted"):
        predict_image(DummyModel(), path, torch.device("cpu"))
