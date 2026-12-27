import torch

from train import NOOP_ID, VOCAB_SIZE, collate_fn, encode_event


def test_encode_event_range_and_errors():
    assert encode_event(["SET", "A", 1]) == 0
    assert encode_event(["QUERY", "A", None]) == 32
    assert encode_event(["NOOP", None, None]) == NOOP_ID == VOCAB_SIZE - 1

    for bad in [["SET", "Z", 1], ["SET", "A", 9], ["BOGUS", "A", 1]]:
        try:
            encode_event(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {bad}")


def test_collate_fn_right_padding():
    t1 = torch.tensor([encode_event(["SET", "A", 2]), encode_event(["QUERY", "A", None])])
    y1 = torch.tensor([-100, 2])
    t2 = torch.tensor([encode_event(["NOOP", None, None])])
    y2 = torch.tensor([-100])

    tokens, targets = collate_fn([(t1, y1), (t2, y2)])
    assert tokens.shape == (2, 2)
    assert targets.shape == (2, 2)
    assert tokens[1, 1].item() == NOOP_ID
    assert targets[1, 1].item() == -100