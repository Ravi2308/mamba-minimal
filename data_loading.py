import gzip
import json
import os
import pickle
import torch
from torch.utils.data import Dataset, DataLoader

# ------------------------------------------------------------
# 2. EVENT TOKENIZATION
# ------------------------------------------------------------

KEYS = list("ABCDEFGH")
VALUES = [1, 2, 3, 4]

EVENT_TO_ID = {}
idx = 0

# SET events: 8 keys x 4 values = 32
for key in KEYS:
    for value in VALUES:
        EVENT_TO_ID[("SET", key, value)] = idx
        idx += 1

# QUERY events: 8 keys
for key in KEYS:
    EVENT_TO_ID[("QUERY", key, None)] = idx
    idx += 1

# NOOP event: 1
EVENT_TO_ID[("NOOP", None, None)] = idx
idx += 1

VOCAB_SIZE = 41
NOOP_ID = EVENT_TO_ID[("NOOP", None, None)]

assert idx == VOCAB_SIZE
assert len(EVENT_TO_ID) == VOCAB_SIZE


def encode_event(event):
    """Convert ['SET', 'A', 3], ['QUERY', 'B', None], or ['NOOP', None, None] to token ID."""
    event_key = tuple(event)
    if event_key not in EVENT_TO_ID:
        raise ValueError(f"Unknown event: {event}")
    return EVENT_TO_ID[event_key]


# ------------------------------------------------------------
# 3. DATA LOADING
# ------------------------------------------------------------

def read_records(path):
    if path.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    raise ValueError(f"Unsupported file format: {path}")


class MemoryDataset(Dataset):
    def __init__(self, path):
        self.records = read_records(path)
        print(f"Loaded {len(self.records)} samples from {path}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        sample = self.records[index]
        events = sample["events"]
        targets = sample["query_targets"]

        if len(events) != len(targets):
            raise ValueError("events and query_targets must have the same length")

        tokens = [encode_event(event) for event in events]
        labels = []

        for event, target in zip(events, targets):
            if event[0] == "QUERY":
                if target is None:
                    raise ValueError("QUERY position has missing target")
                target_int = int(target)
                if not 0 <= target_int <= 4:
                    raise ValueError(f"Invalid query target: {target}")
                labels.append(target_int)
            else:
                labels.append(-100)

        return (
            torch.tensor(tokens, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )
