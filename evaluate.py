import argparse
import os
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from train import (
    KEYS,
    MemoryDataset,
    StateTracker,
    collate_fn,
    load_backbone_classes,
    load_config,
)

DEFAULT_TEST_SPLITS = {
    "test_id_128": "test_id.jsonl.gz",
    "test_ood_256": "test_ood_256.jsonl.gz",
    "test_ood_512": "test_ood_512.jsonl.gz",
    "stress_gap_512": "stress_gap_512.jsonl.gz",
    "stress_overwrite_512": "stress_overwrite_512.jsonl.gz",
}


def sequence_length_bin(length):
    if length <= 64:
        return "1-64"
    if length <= 128:
        return "65-128"
    if length <= 256:
        return "129-256"
    return "257-512"


def delay_bin(delay):
    if delay == 0:
        return "0"
    if delay <= 4:
        return "1-4"
    if delay <= 16:
        return "5-16"
    if delay <= 64:
        return "17-64"
    if delay <= 256:
        return "65-256"
    return "257+"


def overwrite_bin(count):
    if count == 0:
        return "0"
    if count == 1:
        return "1"
    if count <= 3:
        return "2-3"
    if count <= 7:
        return "4-7"
    return "8+"


def interference_bin(count):
    if count == 0:
        return "0"
    if count <= 2:
        return "1-2"
    if count <= 4:
        return "3-4"
    if count <= 7:
        return "5-7"
    return "8+"


def add_metric(stats, category, correct):
    stats[category]["correct"] += int(correct)
    stats[category]["total"] += 1


def metric_to_dataframe(stats, metric_name):
    rows = []
    for category, values in stats.items():
        total = values["total"]
        correct = values["correct"]
        accuracy = (correct / total * 100) if total > 0 else 0.0
        rows.append({metric_name: category, "Correct": correct, "Total": total, "Accuracy (%)": accuracy})
    return pd.DataFrame(rows)


@torch.no_grad()
def evaluate_all_metrics(model, dataset, batch_size, device):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    sequence_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    delay_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    overwrite_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    interference_stats = defaultdict(lambda: {"correct": 0, "total": 0})

    overall_correct = 0
    overall_total = 0
    sample_index = 0
    start_time = time.time()

    for tokens, _ in loader:
        tokens = tokens.to(device)
        predictions = model(tokens).argmax(dim=-1).cpu()

        for i in range(len(tokens)):
            sample = dataset.records[sample_index]
            events = sample["events"]
            targets_raw = sample["query_targets"]
            seq_len = len(events)
            pred = predictions[i, :seq_len].tolist()

            last_set_position = {k: None for k in KEYS}
            set_count = {k: 0 for k in KEYS}
            other_key_sets = {k: 0 for k in KEYS}
            seq_category = sequence_length_bin(seq_len)

            for position, event in enumerate(events):
                event_type, key, _ = event
                if event_type == "SET":
                    for other_key in KEYS:
                        if other_key != key:
                            other_key_sets[other_key] += 1
                    last_set_position[key] = position
                    set_count[key] += 1
                    other_key_sets[key] = 0
                elif event_type == "QUERY":
                    target = targets_raw[position]
                    if target is None:
                        raise ValueError(f"Missing target at QUERY position {position}")
                    target = int(target)
                    is_correct = int(pred[position]) == target

                    overall_correct += int(is_correct)
                    overall_total += 1

                    add_metric(sequence_stats, seq_category, is_correct)

                    last_position = last_set_position[key]
                    if last_position is None:
                        delay_cat = overwrite_cat = interference_cat = "never_set"
                    else:
                        delay_cat = delay_bin(position - last_position - 1)
                        overwrite_cat = overwrite_bin(set_count[key] - 1)
                        interference_cat = interference_bin(other_key_sets[key])

                    add_metric(delay_stats, delay_cat, is_correct)
                    add_metric(overwrite_stats, overwrite_cat, is_correct)
                    add_metric(interference_stats, interference_cat, is_correct)

            sample_index += 1

    runtime = time.time() - start_time
    overall_accuracy = (overall_correct / overall_total * 100) if overall_total > 0 else 0.0

    return {
        "overall_accuracy": overall_accuracy,
        "total_queries": overall_total,
        "correct_queries": overall_correct,
        "sequence_length": metric_to_dataframe(sequence_stats, "Sequence Length"),
        "set_to_query_delay": metric_to_dataframe(delay_stats, "SET-to-QUERY Delay"),
        "overwrite_count": metric_to_dataframe(overwrite_stats, "Overwrite Count"),
        "cross_key_interference": metric_to_dataframe(interference_stats, "Other-key SET Count"),
        "runtime_seconds": runtime,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate baseline or proposed StateTracker checkpoints.")
    parser.add_argument("--model", choices=["baseline", "proposed", "ablation"], required=True)
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--repo-dir", type=str, default=".")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="/content/drive/MyDrive/mamba-minimal/sample_data/dataset",
    )
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    cfg = load_config(args.config)
    if "config" in checkpoint and args.config is None:
        cfg.update(checkpoint["config"])

    mamba_cls, model_args_cls = load_backbone_classes(args.model, args.repo_dir)
    model = StateTracker(mamba_cls, model_args_cls, cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for split_name, filename in DEFAULT_TEST_SPLITS.items():
        path = os.path.join(args.data_dir, filename)
        if not os.path.exists(path):
            print(f"Skipping {split_name}: missing {path}")
            continue

        dataset = MemoryDataset(path)
        metrics = evaluate_all_metrics(model, dataset, batch_size=args.batch_size, device=device)

        print(
            f"[{args.model}] {split_name}: "
            f"Acc={metrics['overall_accuracy']:.2f}% "
            f"({metrics['correct_queries']}/{metrics['total_queries']}) "
            f"in {metrics['runtime_seconds']:.2f}s"
        )

        summary_rows.append(
            {
                "model": args.model,
                "checkpoint": args.checkpoint,
                "dataset": split_name,
                "overall_accuracy_pct": metrics["overall_accuracy"],
                "correct_queries": metrics["correct_queries"],
                "total_queries": metrics["total_queries"],
                "runtime_seconds": metrics["runtime_seconds"],
            }
        )

        prefix = f"{args.model}_{split_name}"
        metrics["sequence_length"].to_csv(results_dir / f"{prefix}_sequence_length.csv", index=False)
        metrics["set_to_query_delay"].to_csv(results_dir / f"{prefix}_delay.csv", index=False)
        metrics["overwrite_count"].to_csv(results_dir / f"{prefix}_overwrite.csv", index=False)
        metrics["cross_key_interference"].to_csv(results_dir / f"{prefix}_interference.csv", index=False)

    metrics_csv = results_dir / "metrics.csv"
    new_df = pd.DataFrame(summary_rows)
    if metrics_csv.exists():
        existing = pd.read_csv(metrics_csv)
        combined = pd.concat([existing, new_df], ignore_index=True).drop_duplicates(
            subset=["model", "dataset"], keep="last"
        )
    else:
        combined = new_df
    combined.to_csv(metrics_csv, index=False)
    print("Updated:", metrics_csv)


if __name__ == "__main__":
    main()