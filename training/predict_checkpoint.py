#!/usr/bin/env python3
"""Regenerate predictions_val.npz / predictions_test.npz for a saved checkpoint.

Inference bundles such as the jasmin_epoch5 zip ship best_model/ and the
thresholds CSV but not the saved predictions that evaluate.py and
risk/score_contracts.py read. This script rebuilds them without retraining:
it reproduces train_distilroberta.py's contract-level validation split (same
seed and --val-frac) and writes the same NPZ format.

Run prepare_dataset.py first so training/data/ matches the checkpoint's data.
Check the result by running evaluate.py on the run and comparing its tuned
thresholds with the ones shipped in the bundle; they should match exactly.

Usage:
    python training/predict_checkpoint.py --run training/outputs/jasmin_epoch5
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

if __package__:
    from .train_distilroberta import ChunkDataset, make_collate, predict
else:
    from train_distilroberta import ChunkDataset, make_collate, predict

REPO_ROOT = Path(__file__).resolve().parents[1]


def validation_indices(train_titles, seed, val_frac):
    # Same contract-level split as train_distilroberta.py.
    unique_titles = sorted(set(train_titles))
    rng = np.random.default_rng(seed)
    n_val = min(len(unique_titles) - 1, max(1, int(len(unique_titles) * val_frac)))
    val_titles = set(rng.choice(unique_titles, size=n_val, replace=False))
    return [i for i, t in enumerate(train_titles) if t in val_titles]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory containing best_model/")
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "training/data"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    run, data_dir = Path(args.run), Path(args.data_dir)
    train_data = torch.load(data_dir / "train_tokenized.pt")
    test_data = torch.load(data_dir / "test_tokenized.pt")
    categories = json.loads((data_dir / "labels.json").read_text(encoding="utf-8"))

    val_idx = validation_indices(np.array(train_data["contract_title"]), args.seed, args.val_frac)
    test_idx = list(range(len(test_data["input_ids"])))
    print(f"val chunks: {len(val_idx)} | test chunks: {len(test_idx)}")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    use_amp = device.type == "cuda"
    tokenizer = AutoTokenizer.from_pretrained(run / "best_model")
    model = AutoModelForSequenceClassification.from_pretrained(run / "best_model").to(device)
    collate = make_collate(tokenizer)

    for name, data, idx in [("val", train_data, val_idx), ("test", test_data, test_idx)]:
        loader = DataLoader(ChunkDataset(data, idx), batch_size=args.batch_size, collate_fn=collate)
        probs, labels, masks = predict(model, loader, device, use_amp)
        np.savez_compressed(
            run / f"predictions_{name}.npz",
            probs=probs, labels=labels, masks=masks,
            chunk_index=np.array(idx),
            contract_title=np.array([data["contract_title"][i] for i in idx]),
            categories=np.array(categories),
        )
        print(f"Wrote {run / f'predictions_{name}.npz'} {probs.shape}")


if __name__ == "__main__":
    main()
