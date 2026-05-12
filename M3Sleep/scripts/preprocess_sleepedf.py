"""Preprocess raw Sleep-EDF records into manifest-based tensors."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List

import mne
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocessing import INVALID_STAGES, STAGE_MAP, ProcessedRecording, save_processed_recording, trim_wake_edges, zscore_per_channel


CHANNEL_MAP = {
    "fpz_cz": "EEG Fpz-Cz",
    "pz_oz": "EEG Pz-Oz",
    "eog": "EOG horizontal",
}


def annotations_to_epoch_labels(annotations, total_epochs: int) -> np.ndarray:
    """Convert EDF annotations to per-epoch integer labels."""

    labels = np.full(total_epochs, fill_value=-1, dtype=np.int64)
    for onset, duration, description in zip(annotations.onset, annotations.duration, annotations.description):
        if description in INVALID_STAGES:
            continue
        if description not in STAGE_MAP:
            continue
        start_epoch = int(round(onset / 30.0))
        epoch_count = int(round(duration / 30.0))
        for epoch_idx in range(start_epoch, start_epoch + epoch_count):
            if 0 <= epoch_idx < total_epochs:
                labels[epoch_idx] = STAGE_MAP[description]
    return labels


def process_pair(psg_path: Path, hyp_path: Path, output_dir: Path, trim_wake_minutes: int, sample_rate: int) -> Dict[str, str]:
    """Process one PSG + hypnogram pair."""

    raw = mne.io.read_raw_edf(psg_path, preload=True, verbose="ERROR")
    raw.pick(list(CHANNEL_MAP.values()))
    raw.resample(sample_rate)
    annotations = mne.read_annotations(str(hyp_path))

    data = raw.get_data()
    total_samples = data.shape[1]
    epoch_len = sample_rate * 30
    total_epochs = total_samples // epoch_len
    data = data[:, : total_epochs * epoch_len].reshape(len(CHANNEL_MAP), total_epochs, epoch_len)

    labels = annotations_to_epoch_labels(annotations, total_epochs)
    valid = labels >= 0
    labels = labels[valid]
    data = data[:, valid, :]

    if trim_wake_minutes > 0:
        keep = trim_wake_edges(labels, max_edge_wake_epochs=trim_wake_minutes * 2)
        labels = labels[keep]
        data = data[:, keep, :]

    signals = {
        key: np.stack([zscore_per_channel(epoch) for epoch in data[idx]], axis=0)
        for idx, key in enumerate(CHANNEL_MAP.keys())
    }

    record_id = psg_path.stem.replace("-PSG", "")
    subject_id = record_id[:5]
    path = save_processed_recording(
        ProcessedRecording(subject_id=subject_id, record_id=record_id, signals=signals, labels=labels),
        output_dir,
    )
    return {"subject_id": subject_id, "record_id": record_id, "path": str(path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Sleep-EDF into epoch tensors.")
    parser.add_argument("--raw-dir", type=str, required=True, help="Directory containing raw PSG and hypnogram EDF files.")
    parser.add_argument("--out-dir", type=str, required=True, help="Directory to store processed tensors and manifest.")
    parser.add_argument("--sample-rate", type=int, default=100)
    parser.add_argument("--trim-wake-minutes", type=int, default=30)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    psg_files = sorted(raw_dir.glob("*PSG.edf"))
    manifest_rows: List[Dict[str, str]] = []
    for psg_path in psg_files:
        hyp_path = psg_path.with_name(psg_path.name.replace("PSG.edf", "Hypnogram.edf"))
        if not hyp_path.exists():
            print(f"Skip {psg_path.name}: hypnogram missing")
            continue
        row = process_pair(psg_path, hyp_path, out_dir, args.trim_wake_minutes, args.sample_rate)
        manifest_rows.append(row)
        print(f"Processed {row['record_id']}")

    pd.DataFrame(manifest_rows).to_csv(out_dir / "manifest.csv", index=False)
    print(f"Saved manifest to {out_dir / 'manifest.csv'}")


if __name__ == "__main__":
    main()
