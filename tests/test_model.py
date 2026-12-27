import pytest
import torch
import torch.nn as nn

from train import StateTracker, collate_fn, encode_event, load_backbone_classes

@pytest.mark.parametrize("model_key", ["baseline", "proposed"])
def test_forward_and_backward(model_key):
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
    model = StateTracker(mamba_cls, args_cls, cfg)

    t1 = torch.tensor([encode_event(["SET", "A", 1]), encode_event(["QUERY", "A", None])])
    y1 = torch.tensor([-100, 1])
    t2 = torch.tensor([encode_event(["NOOP", None, None]), encode_event(["QUERY", "B", None])])
    y2 = torch.tensor([-100, 0])
    tokens, targets = collate_fn([(t1, y1), (t2, y2)])

    logits = model(tokens)
    assert logits.shape == (2, 2, 5)
    assert torch.isfinite(logits).all()

    loss = nn.CrossEntropyLoss(ignore_index=-100)(logits.reshape(-1, 5), targets.reshape(-1))
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum().item() > 0 for g in grads)