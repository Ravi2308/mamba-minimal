import argparse
import gzip
import importlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

try:
    import yaml
except ImportError:
    yaml = None


# ------------------------------------------------------------
# EVENT TOKENIZATION
# ------------------------------------------------------------

KEYS = list("ABCDEFGH")
VALUES = [1, 2, 3, 4]

EVENT_TO_ID = {}
_idx = 0
for key in KEYS:
    for value in VALUES:
        EVENT_TO_ID[("SET", key, value)] = _idx
        _idx += 1
for key in KEYS:
    EVENT_TO_ID[("QUERY", key, None)] = _idx
    _idx += 1
EVENT_TO_ID[("NOOP", None, None)] = _idx
_idx += 1

VOCAB_SIZE = 41
NOOP_ID = EVENT_TO_ID[("NOOP", None, None)]
assert _idx == VOCAB_SIZE


def encode_event(event):
    event_key = tuple(event)
    if event_key not in EVENT_TO_ID:
        raise ValueError(f"Unknown event: {event}")
    return EVENT_TO_ID[event_key]


# ------------------------------------------------------------
# DATASET & COLLATE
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

        return torch.tensor(tokens, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def collate_fn(batch):
    tokens, targets = zip(*batch)
    max_len = max(len(x) for x in tokens)
    padded_tokens = torch.full((len(batch), max_len), fill_value=NOOP_ID, dtype=torch.long)
    padded_targets = torch.full((len(batch), max_len), fill_value=-100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(tokens, targets)):
        seq_len = len(x)
        padded_tokens[i, :seq_len] = x
        padded_targets[i, :seq_len] = y
    return padded_tokens, padded_targets


# ------------------------------------------------------------
# MODEL LOADER
# ------------------------------------------------------------

MODEL_MODULES = {
    "baseline": "model",
    "proposed": "model_new",
    "ablation": "model_ablation"
}


def load_backbone_classes(model_choice, repo_dir=None):
    if repo_dir:
        repo_path = str(Path(repo_dir).resolve())
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
    module_name = MODEL_MODULES[model_choice]
    mod = importlib.import_module(module_name)
    return mod.Mamba, mod.ModelArgs


class StateTracker(nn.Module):
    def __init__(self, mamba_cls, model_args_cls, cfg):
        super().__init__()
        args = model_args_cls(
            d_model=cfg["d_model"],
            n_layer=cfg["n_layer"],
            d_state=cfg["d_state"],
            expand=cfg["expand"],
            d_conv=cfg["d_conv"],
            vocab_size=VOCAB_SIZE,
        )
        self.backbone = mamba_cls(args)
        self.head = nn.Linear(cfg["d_model"], cfg["num_classes"])

    def forward(self, tokens):
        x = self.backbone.embedding(tokens)
        for layer in self.backbone.layers:
            x = layer(x)
        x = self.backbone.norm_f(x)
        return self.head(x)


# ------------------------------------------------------------
# EVAL & TRAIN
# ------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, criterion, num_classes, device):
    model.eval()
    total_correct = 0
    total_queries = 0
    total_loss = 0.0
    batches_with_queries = 0

    for tokens, targets in loader:
        tokens = tokens.to(device)
        targets = targets.to(device)

        logits = model(tokens)
        loss = criterion(logits.reshape(-1, num_classes), targets.reshape(-1))

        mask = targets != -100
        predictions = logits.argmax(dim=-1)
        total_correct += ((predictions == targets) & mask).sum().item()
        total_queries += mask.sum().item()

        if mask.any():
            total_loss += loss.item()
            batches_with_queries += 1

    accuracy = total_correct / total_queries if total_queries > 0 else 0.0
    avg_loss = total_loss / batches_with_queries if batches_with_queries > 0 else 0.0
    return avg_loss, accuracy


def load_config(config_path):
    defaults = {
        "seed": 42,
        "batch_size": 16,
        "lr": 1e-3,
        "weight_decay": 0.01,
        "epochs": 30,
        "max_steps": 300,
        "d_model": 32,
        "n_layer": 1,
        "d_state": 8,
        "expand": 2,
        "d_conv": 4,
        "num_classes": 5,
    }
    if not config_path:
        return defaults
    if yaml is None:
        raise RuntimeError("PyYAML is required for --config (pip install pyyaml)")
    with open(config_path, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    defaults.update(loaded)
    return defaults


def parse_args():
    parser = argparse.ArgumentParser(description="Train StateTracker with baseline or proposed Mamba.")
    parser.add_argument(
        "--model",
        choices=["baseline", "proposed", "ablation"],
        default="proposed",
        help="baseline -> model.py, proposed -> model_new.py, ablation -> model_ablation.py ",
    )
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config path")
    parser.add_argument("--repo-dir", type=str, default=".", help="Directory containing model.py / model_new.py")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="/content/drive/MyDrive/mamba-minimal/sample_data/dataset",
    )
    parser.add_argument("--save-path", type=str, default=None, help="Checkpoint output path (.pt)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["lr"] = args.lr
    if args.seed is not None:
        cfg["seed"] = args.seed

    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, "| Model:", args.model)

    train_dataset = MemoryDataset(os.path.join(args.data_dir, "train.jsonl.gz"))
    val_dataset = MemoryDataset(os.path.join(args.data_dir, "val.jsonl.gz"))

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=len(train_dataset) >= cfg["batch_size"],
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
    )

    mamba_cls, model_args_cls = load_backbone_classes(args.model, args.repo_dir)
    model = StateTracker(mamba_cls, model_args_cls, cfg).to(device)
    print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    save_path = args.save_path or f"checkpoints/best_{args.model}.pt"
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    best_val_accuracy = 0.0
    global_step = 0
    start_time = time.time()

    for epoch in range(cfg["epochs"]):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0

        for tokens, targets in train_loader:
            tokens = tokens.to(device)
            targets = targets.to(device)

            logits = model(tokens)
            loss = criterion(logits.reshape(-1, cfg["num_classes"]), targets.reshape(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            with torch.no_grad():
                predictions = logits.argmax(dim=-1)
                mask = targets != -100
                correct += ((predictions == targets) & mask).sum().item()
                total += mask.sum().item()

            global_step += 1
            if global_step % 50 == 0:
                print(f"Step {global_step}/{cfg['max_steps']} Loss: {loss.item():.4f}")
            if global_step >= cfg["max_steps"]:
                break

        val_loss, val_accuracy = evaluate(model, val_loader, criterion, cfg["num_classes"], device)
        train_accuracy = correct / total if total > 0 else 0.0
        avg_train_loss = epoch_loss / max(1, len(train_loader))

        print(
            f"\nEpoch {epoch + 1} | Steps {global_step} | "
            f"Train Loss {avg_train_loss:.4f} | Train Acc {train_accuracy:.4f} | "
            f"Val Loss {val_loss:.4f} | Val Acc {val_accuracy:.4f}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(
                {
                    "model_key": args.model,
                    "config": cfg,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "step": global_step,
                    "epoch": epoch,
                    "val_accuracy": val_accuracy,
                },
                save_path,
            )

        if global_step >= cfg["max_steps"]:
            break

    elapsed = time.time() - start_time
    print(f"\nTraining completed in {elapsed:.2f}s. Best val acc: {best_val_accuracy:.4f}")
    print("Saved checkpoint to:", save_path)


if __name__ == "__main__":
    main()