import pytest
import torch

from train import NOOP_ID, StateTracker, encode_event, load_backbone_classes


@pytest.mark.parametrize("model_key", ["baseline", "proposed"])
def test_prefix_causality_and_padding_invariance(model_key):
    try:
        mamba_cls, args_cls = load_backbone_classes(model_key, ".")
    except (ImportError, ModuleNotFoundError):
        pytest.skip(f"Backbone module for {model_key} not present")

    cfg = {
        "d_model": 32,
        "n_layer": 1,
        "d_state": 8,
        "expand": 2,
        "d_conv": 4,
        "num_classes": 5,
    }
    model = StateTracker(mamba_cls, args_cls, cfg).eval()

    seq = torch.tensor([[
        encode_event(["SET", "A", 3]),
        encode_event(["QUERY", "A", None]),
        encode_event(["SET", "B", 1]),
        encode_event(["QUERY", "B", None]),
    ]])
    mutated = seq.clone()
    mutated[0, 3] = encode_event(["QUERY", "A", None])

    with torch.no_grad():
        logits_orig = model(seq)
        logits_mut = model(mutated)
        assert torch.allclose(logits_orig[:, :3, :], logits_mut[:, :3, :], atol=1e-5)

        padded = torch.cat([seq, torch.full((1, 2), NOOP_ID, dtype=torch.long)], dim=1)
        logits_pad = model(padded)
        assert torch.allclose(logits_orig, logits_pad[:, :4, :], atol=1e-5)