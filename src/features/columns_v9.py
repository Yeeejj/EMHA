"""
Frozen left-to-right column sequences for v9's within-task level --
EXPLORATORY, post hoc (EVALUATION_PROTOCOL.md section 9, Deviation 11).

The v1 CNN-HMM read layer3 column sequences from ResNet18s fine-tuned on the
same images (run_hybrid.py, LIMITATION). v9 keeps v1's input path exactly
(EmotionCNN: 1-channel conv1 from the summed RGB filters, ImageNet input
rescaling, the project eval transform, HMMV9Config.column_layer averaged
over height -> one 256-value frame per column) but loads NO checkpoint: the
backbone is the frozen torchvision ResNet18 with HMMV9Config.column_weights.
No label is read anywhere, so the caches cover every crop of every
respondent and are computed once.

Cache, one file per family in HMMV9Config.column_families:

    results/<columns_subdir>/columns_<family>.npz
        frames (sum of lengths, 256) float32, lengths, participant_id, cell,
        cache_key, weights, layer

cache_key hashes the settings, the family's manifest rows and the bytes of
every processed image. A matching cache is skipped; a different one is
refused (v9 runs once; never overwrite a cache that fit may have used).

    python -m src.features.columns_v9 [--device cuda]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.transforms import NORMALIZE_MEAN, NORMALIZE_STD
from src.utils.config import config
from src.utils.paths import read_manifest

ARCH = "resnet18"


def columns_dir(cfg=config) -> Path:
    return cfg.paths.results_dir / cfg.hmm_v9.columns_subdir


def columns_path(family: str, cfg=config) -> Path:
    return columns_dir(cfg) / f"columns_{family}.npz"


def cnn_config(cfg=config):
    """v1's CNNConfig with the frozen ImageNet weights (no fine-tuning)."""
    h = cfg.hmm_v9
    weights = h.column_weights
    return replace(
        cfg.cnn,
        backbone=ARCH,
        use_pretrained=weights is not None,
        weights=weights if weights is not None else cfg.cnn.weights,
        seq_layer=h.column_layer,
    )


def build_backbone(device: str, cfg=config):
    """EmotionCNN in eval mode, frozen, no checkpoint loaded."""
    import torch

    from src.models.cnn import EmotionCNN

    torch.manual_seed(cfg.training.seed)  # the unused head only
    model = EmotionCNN(cnn_config(cfg))
    for param in model.parameters():
        param.requires_grad_(False)
    return model.eval().to(device)


def _settings(cfg=config) -> tuple:
    c = cnn_config(cfg)
    return (
        ARCH,
        str(cfg.hmm_v9.column_weights),
        c.seq_layer,
        c.imagenet_input_norm,
        c.input_channels,
        NORMALIZE_MEAN,
        NORMALIZE_STD,
    )


def cache_key(family_df: pd.DataFrame, cfg=config) -> str:
    h = hashlib.sha256()
    h.update(repr(_settings(cfg)).encode())
    for pid, cell, path in zip(
        family_df["participant_id"], family_df["cell"], family_df["processed_path"]
    ):
        h.update(f"{pid}|{cell}|".encode())
        h.update(hashlib.sha256(Path(path).read_bytes()).digest())
    return h.hexdigest()


def _stored_key(path: Path) -> str | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return str(z["cache_key"]) if "cache_key" in z.files else ""


def extract(paths: list, family: str, model, device: str, cfg=config) -> list:
    """One (W', 256) float32 array per path, in order."""
    import torch
    from PIL import Image

    from src.data.transforms import get_eval_transform

    transform = get_eval_transform(cfg, family)
    size = cfg.hmm_v9.column_batch_size
    out = []
    with torch.no_grad():
        for start in range(0, len(paths), size):
            batch = []
            for path in paths[start : start + size]:
                with Image.open(path) as img:
                    batch.append(transform(img.convert("L")))
            seq = model.extract_sequence_features(torch.stack(batch).to(device))
            out += [s.astype(np.float32) for s in seq.cpu().numpy()]
    return out


def run(device: str | None = None, cfg=config) -> list:
    """Cache the column sequences of every crop of each column family."""
    from src.features.embeddings import resolve_device

    device = resolve_device(device or cfg.embedding.device)
    manifest_path = cfg.paths.metadata_dir / "processed_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{manifest_path} not found; run python -m src.preprocessing.pipeline."
        )
    manifest = read_manifest(manifest_path, cfg)
    manifest = manifest.sort_values(["participant_id", "cell"]).reset_index(drop=True)
    columns_dir(cfg).mkdir(parents=True, exist_ok=True)
    model, written = None, []
    for family in cfg.hmm_v9.column_families:
        family_df = manifest[manifest["task_family"] == family]
        if family_df.empty:
            raise ValueError(f"no {family} crops in {manifest_path}")
        path = columns_path(family, cfg)
        key = cache_key(family_df, cfg)
        stored = _stored_key(path)
        if stored == key:
            print(f"{family:8s}: cache up to date ({len(family_df)} crops) {path}")
            written.append(path)
            continue
        if stored is not None:
            raise RuntimeError(
                f"{path} exists with different settings or images; v9 column "
                "caches are computed once (Deviation 11). Log an addendum "
                "before replacing it; never delete it silently."
            )
        if model is None:
            model = build_backbone(device, cfg)
        seqs = extract(list(family_df["processed_path"]), family, model, device, cfg)
        lengths = np.array([len(s) for s in seqs], dtype=np.int64)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(
            tmp,
            frames=np.concatenate(seqs).astype(np.float32),
            lengths=lengths,
            participant_id=family_df["participant_id"].to_numpy(dtype=str),
            cell=family_df["cell"].to_numpy(dtype=str),
            cache_key=np.array(key),
            weights=np.array(str(cfg.hmm_v9.column_weights)),
            layer=np.array(cfg.hmm_v9.column_layer),
        )
        tmp.replace(path)
        print(
            f"{family:8s}: {len(seqs)} crops on {device}, column length "
            f"min {lengths.min()} / median {int(np.median(lengths))} / max "
            f"{lengths.max()} -> {path}"
        )
        written.append(path)
    return written


def load_columns(family: str, cfg=config) -> dict:
    """{(participant_id, cell): (T, 256) float array} from the family cache."""
    path = columns_path(family, cfg)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found; run python -m src.features.columns_v9"
        )
    with np.load(path, allow_pickle=False) as z:
        frames, lengths = z["frames"], z["lengths"]
        keys = list(zip(z["participant_id"].astype(str), z["cell"].astype(str)))
    if int(lengths.sum()) != len(frames):
        raise ValueError(f"{path}: lengths do not add up to the frame count")
    out, start = {}, 0
    for key, n in zip(keys, lengths):
        if key in out:
            raise ValueError(f"{path}: crop {key} appears twice")
        out[key] = frames[start : start + int(n)].astype(float)
        start += int(n)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default=None, help="cpu | cuda (default: auto)")
    args = parser.parse_args()
    try:
        run(device=args.device)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
