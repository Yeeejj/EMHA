"""
Frozen ConvNeXt-Tiny embeddings for every processed crop -- v12, EXPLORATORY
(EVALUATION_PROTOCOL.md section 9, Deviation 15; DOCS/plans/v12_plan.txt).

torchvision convnext_tiny with ConvNeXt_Tiny_Weights[V12Config.weights]
(multi-weight API); the classifier's final Linear is replaced by Identity,
so the output is the 768-dim layer-normed global-average-pooled feature.
Eval mode, no gradients. Input handling is exactly the v1 ResNet18
embeddings' (src.features.embeddings): processed crops through the
project's eval transform, its mean=0.5/std=0.5 normalization undone, the
channel repeated to 3, ImageNet mean/std applied. No resize or crop: each
family keeps its fixed canvas (the adaptive pooling handles any size).

No scaler or PCA is fit here; run_v12 fits them inside CV folds on
training respondents only.

Cache: results/<EmbeddingConfig.output_subdir>/<backbone_prefix>_<family>.npz
with the same arrays as the ResNet18 cache (embeddings, participant_id,
cell, cache_key), so run_baselines._embedding_sets reads it unchanged. The
key hashes the family's manifest rows, the bytes of every processed image
and the backbone settings; a matching key skips recomputation.

    python -m src.features.embeddings_v12 [--device cuda]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from src.data.transforms import NORMALIZE_MEAN, NORMALIZE_STD, get_eval_transform
from src.features.embeddings import (
    FAMILIES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    _cache_matches,
    _to_imagenet_input,
    resolve_device,
)
from src.utils.config import config
from src.utils.paths import read_manifest

ARCH = "convnext_tiny"


def cache_path(family: str, cfg=config) -> Path:
    out = cfg.paths.results_dir / cfg.embedding.output_subdir
    return out / f"{cfg.score_v12.backbone_prefix}_{family}.npz"


def load_backbone(device: str, cfg=config) -> torch.nn.Module:
    """Frozen ConvNeXt-Tiny feature extractor (classifier Linear = Identity).

    V12Config.weights None gives random init (tests, no download).
    """
    weights = cfg.score_v12.weights
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights[weights] if weights else None)
    model.classifier[-1] = torch.nn.Identity()
    for param in model.parameters():
        param.requires_grad_(False)
    return model.eval().to(resolve_device(device))


def check_imagenet_stats(cfg=config) -> None:
    """The v1 input handling uses ResNet18's ImageNet mean/std; ConvNeXt's
    weights must expect the same, or the inputs would be mis-normalized."""
    if not cfg.score_v12.weights:
        return
    t = ConvNeXt_Tiny_Weights[cfg.score_v12.weights].transforms()
    if list(t.mean) != IMAGENET_MEAN or list(t.std) != IMAGENET_STD:
        raise ValueError("ConvNeXt weights expect other ImageNet mean/std")


def embed_crops(paths: list, family: str, device: str, model, cfg=config):
    """(len(paths), V12Config.embed_dim) float32 embeddings, in path order."""
    transform = get_eval_transform(cfg, family)
    size = cfg.score_v12.batch_size
    out = np.zeros((len(paths), cfg.score_v12.embed_dim), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(paths), size):
            batch = []
            for path in paths[start : start + size]:
                with Image.open(path) as img:
                    batch.append(_to_imagenet_input(transform(img.convert("L"))))
            feats = model(torch.stack(batch).to(device))
            if feats.shape[1] != cfg.score_v12.embed_dim:
                raise ValueError(
                    f"backbone gives {feats.shape[1]} features, "
                    f"V12Config.embed_dim is {cfg.score_v12.embed_dim}"
                )
            out[start : start + len(batch)] = feats.cpu().numpy()
    return out


def cache_key(family_df: pd.DataFrame, cfg=config) -> str:
    h = hashlib.sha256()
    settings = (
        ARCH,
        str(cfg.score_v12.weights),
        cfg.score_v12.embed_dim,
        IMAGENET_MEAN,
        IMAGENET_STD,
        NORMALIZE_MEAN,
        NORMALIZE_STD,
    )
    h.update(repr(settings).encode())
    for pid, cell, path in zip(
        family_df["participant_id"], family_df["cell"], family_df["processed_path"]
    ):
        h.update(f"{pid}|{cell}|".encode())
        h.update(hashlib.sha256(Path(path).read_bytes()).digest())
    return h.hexdigest()


def run(device: str | None = None, cfg=config) -> list:
    """Embed every processed crop, one cache file per family; the paths."""
    device = resolve_device(device or cfg.embedding.device)
    check_imagenet_stats(cfg)
    manifest_path = cfg.paths.metadata_dir / "processed_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{manifest_path} not found; run python -m src.preprocessing.pipeline."
        )
    manifest = read_manifest(manifest_path)
    manifest = manifest.sort_values(["participant_id", "cell"]).reset_index(drop=True)
    model, written = None, []
    for family in FAMILIES:
        family_df = manifest[manifest["task_family"] == family]
        if family_df.empty:
            continue
        out_path = cache_path(family, cfg)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        key = cache_key(family_df, cfg)
        if _cache_matches(out_path, key):
            print(f"{family:8s}: cache up to date ({len(family_df)} crops) {out_path}")
            written.append(out_path)
            continue
        if model is None:
            model = load_backbone(device, cfg)
        paths = [Path(p) for p in family_df["processed_path"]]
        emb = embed_crops(paths, family, device, model, cfg)
        if not np.isfinite(emb).all():
            raise ValueError(f"{family}: non-finite embeddings")
        tmp = out_path.with_name(out_path.stem + ".tmp.npz")
        np.savez_compressed(
            tmp,
            embeddings=emb,
            participant_id=family_df["participant_id"].to_numpy(dtype=str),
            cell=family_df["cell"].to_numpy(dtype=str),
            cache_key=np.array(key),
        )
        tmp.replace(out_path)
        print(f"{family:8s}: embedded {emb.shape} on {device} -> {out_path}")
        written.append(out_path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Cache frozen ConvNeXt-Tiny (v12).")
    parser.add_argument("--device", default=None, help="cpu | cuda (default auto)")
    args = parser.parse_args()
    try:
        run(device=args.device)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
