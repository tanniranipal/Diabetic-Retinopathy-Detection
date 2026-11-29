import pytest
import torch

from dr_project.models import build_model


@pytest.mark.parametrize("name", ["resnet50", "efficientnet_b0", "densenet121", "vgg16_bn", "vit_b_16"])
def test_output_shape(name):
    m, info = build_model(name, pretrained=False)
    m.eval()
    with torch.no_grad():
        out = m(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 1) and info["n_params"] > 1e6


def test_checkpoint_reload_identical(tmp_path):
    torch.manual_seed(0)
    m, _ = build_model("efficientnet_b0", pretrained=False)
    m.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        a = m(x)
    torch.save({"state_dict": m.state_dict()}, tmp_path / "c.pt")
    m2, _ = build_model("efficientnet_b0", pretrained=False)
    m2.load_state_dict(torch.load(tmp_path / "c.pt", weights_only=True)["state_dict"])
    m2.eval()
    with torch.no_grad():
        assert torch.allclose(a, m2(x))
