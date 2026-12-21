"""
v12 -- label-free handwriting adaptation of the v1 backbone. EXPLORATORY,
post hoc, pre-registered (EVALUATION_PROTOCOL.md section 9, Deviation 15;
DOCS/plans/v12_plan.txt). Never part of the primary claim.

Per outer fold f, a copy of the ImageNet ResNet18 (the src/features/
embeddings.py input path) is adapted with SimCLR on the processed crops of
every labeled respondent OUTSIDE fold f (middle band included). No label is
read here: the adaptation set is chosen by folds.csv alone, and the loss
compares two views of the same crop. Fold-f crops are never seen in
training; they are only embedded afterwards by the fold-f network.

Views (V12Config + AugmentConfig): pure translation up to translate_frac of
each side (paper fill), brightness/contrast jitter, occasional light
Gaussian blur. Nothing else (CLAUDE.md Accuracy Strategy): no rotation,
scaling, shear, flips, erasing, stretch-resize or binarization.

Training: V12Config.trainable_layers (layer3, layer4) and the projection
head train with AdamW (lr_backbone, lr_head, weight_decay) and a cosine
schedule over every batch of every epoch; conv1, bn1, layer1 and layer2 are
frozen and kept in eval mode (BatchNorm statistics fixed). The canvases of
the three task families differ, so each batch holds one family; every crop
is visited once per epoch and the order of the batches is shuffled with
the seed. No early stopping and no epoch selection.

Outputs (v12 paths only):
  models/adapt_v12/fold<f>.pt            adapted backbone state_dict
  models/adapt_v12/fold<f>.json          adaptation ids, loss per epoch
  results/adapt_v12/primary/embeddings/fold<f>_<family>.npz
      embeddings (n, 512), participant_id, cell (every labeled crop)
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from src.data.transforms import (
    BLUR_KERNEL_SIZE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    _paper_fill_value,
    get_eval_transform,
)
from src.features.embeddings import EMBED_DIM, _to_imagenet_input, resolve_device
from src.training.splits import assert_no_leakage
from src.utils.config import config
from src.utils.paths import read_manifest
from src.utils.seed import set_seed

FAMILIES = ("drawing", "word", "cursive")
MANIFEST_COLUMNS = ("participant_id", "cell", "task_family", "processed_path")


# ---------------------------------------------------------------- paths


def model_dir(cfg=config) -> Path:
    return cfg.paths.models_dir / cfg.adapt_v12.model_subdir


def checkpoint_path(fold: int, cfg=config) -> Path:
    return model_dir(cfg) / f"fold{fold}.pt"


def record_path(fold: int, cfg=config) -> Path:
    return model_dir(cfg) / f"fold{fold}.json"


def embeddings_dir(cfg=config) -> Path:
    a = cfg.adapt_v12
    return cfg.paths.results_dir / a.output_subdir / a.analysis / "embeddings"


def embeddings_path(fold: int, family: str, cfg=config) -> Path:
    return embeddings_dir(cfg) / f"fold{fold}_{family}.npz"


# ---------------------------------------------------------------- data


def read_crops(ids, cfg=config) -> pd.DataFrame:
    """Processed-manifest rows of ids, sorted (participant_id, cell)."""
    path = cfg.paths.metadata_dir / "processed_manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found; run python -m src.preprocessing.pipeline"
        )
    manifest = read_manifest(path, cfg)
    missing = set(MANIFEST_COLUMNS) - set(manifest.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    ids = {str(p) for p in ids}
    rows = manifest[manifest["participant_id"].astype(str).isin(ids)]
    rows = rows.sort_values(["participant_id", "cell"], kind="mergesort")
    absent = ids - set(rows["participant_id"].astype(str))
    if absent:
        raise ValueError(f"no processed crops for {len(absent)}: {sorted(absent)[:5]}")
    return rows.reset_index(drop=True)[list(MANIFEST_COLUMNS)]


def adaptation_ids(fold: int, folds: pd.DataFrame, labeled) -> tuple:
    """(adaptation ids, fold-f ids): every labeled respondent outside fold f
    adapts; fold f (test and middle band alike) is never in it."""
    labeled = {str(p) for p in labeled}
    of = folds.assign(participant_id=folds["participant_id"].astype(str))
    of = of[of["participant_id"].isin(labeled)]
    inside = sorted(of.loc[of["outer_fold"] == fold, "participant_id"])
    outside = sorted(of.loc[of["outer_fold"] != fold, "participant_id"])
    assert_no_leakage(outside, inside)
    return outside, inside


# ---------------------------------------------------------------- views


class RandomFractionTranslate:
    """Pure integer translation up to frac of each side (no rotation, scale
    or shear terms); exposed canvas gets the paper value."""

    def __init__(self, frac: float, fill: int):
        if not 0.0 <= frac < 0.5:
            raise ValueError("translate_frac must be in [0, 0.5)")
        self.frac = frac
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        mx, my = int(round(self.frac * w)), int(round(self.frac * h))
        dx = random.randint(-mx, mx) if mx else 0
        dy = random.randint(-my, my) if my else 0
        if dx == 0 and dy == 0:
            return img
        return img.transform(
            img.size, Image.AFFINE, (1, 0, -dx, 0, 1, -dy), fillcolor=self.fill
        )


def view_transform(cfg=config):
    """One SimCLR view: translation, brightness/contrast, light blur, then
    the project's ToTensor + Normalize. Allowed augmentations only."""
    aug = cfg.augment
    return transforms.Compose(
        [
            RandomFractionTranslate(
                cfg.adapt_v12.translate_frac, _paper_fill_value(cfg)
            ),
            transforms.ColorJitter(brightness=aug.brightness, contrast=aug.contrast),
            transforms.RandomApply(
                [
                    transforms.GaussianBlur(
                        kernel_size=BLUR_KERNEL_SIZE, sigma=aug.blur_sigma
                    )
                ],
                p=aug.blur_prob,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        ]
    )


# ---------------------------------------------------------------- model


class SimCLRNet(nn.Module):
    """ResNet18 (fc = Identity) + MLP projection head (discarded later)."""

    def __init__(self, cfg=config):
        super().__init__()
        a = cfg.adapt_v12
        self.backbone = resnet18(
            weights=ResNet18_Weights[a.weights] if a.weights else None
        )
        self.backbone.fc = nn.Identity()
        self.head = nn.Sequential(
            nn.Linear(EMBED_DIM, a.proj_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(a.proj_hidden, a.proj_dim),
        )
        self.trainable = tuple(a.trainable_layers)
        for name, module in self.backbone.named_children():
            keep = name in self.trainable
            for param in module.parameters():
                param.requires_grad_(keep)

    def train(self, mode: bool = True):
        """Frozen backbone children stay in eval mode (fixed BN statistics)."""
        super().train(mode)
        for name, module in self.backbone.named_children():
            if name not in self.trainable:
                module.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    """SimCLR NT-Xent loss over a batch of n positive pairs (2n views)."""
    n = z1.shape[0]
    if n < 2:
        raise ValueError("NT-Xent needs at least 2 pairs per batch")
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.T / temperature
    sim = sim.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=z.device), -1e9)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


def optimizer_for(net: SimCLRNet, cfg=config) -> torch.optim.Optimizer:
    a = cfg.adapt_v12
    backbone = [p for p in net.backbone.parameters() if p.requires_grad]
    return torch.optim.AdamW(
        [
            {"params": backbone, "lr": a.lr_backbone},
            {"params": list(net.head.parameters()), "lr": a.lr_head},
        ],
        weight_decay=a.weight_decay,
    )


def epoch_batches(crops: pd.DataFrame, rng: np.random.Generator, cfg=config) -> list:
    """[(family, row indices)] covering every crop once, one family per
    batch, batch order shuffled. A trailing single crop joins the previous
    batch of its family (NT-Xent needs two pairs)."""
    size = cfg.adapt_v12.batch_size
    batches = []
    for family in FAMILIES:
        idx = np.flatnonzero(crops["task_family"].to_numpy() == family)
        if len(idx) == 0:
            continue
        idx = rng.permutation(idx)
        chunks = [idx[s : s + size] for s in range(0, len(idx), size)]
        if len(chunks) > 1 and len(chunks[-1]) < 2:
            chunks[-2] = np.concatenate([chunks[-2], chunks.pop()])
        batches += [(family, c) for c in chunks if len(c) >= 2]
    order = rng.permutation(len(batches))
    return [batches[i] for i in order]


def _views(paths, view) -> torch.Tensor:
    out = []
    for path in paths:
        with Image.open(path) as img:
            out.append(_to_imagenet_input(view(img.convert("L"))))
    return torch.stack(out)


def adapt_fold(fold: int, crops: pd.DataFrame, cfg=config, device=None) -> dict:
    """Train the fold-f network on crops (adaptation set only); save the
    backbone and a record. Returns the record."""
    a = cfg.adapt_v12
    device = resolve_device(device or a.device)
    set_seed(a.seed + fold)
    rng = np.random.default_rng(a.seed + fold)
    net = SimCLRNet(cfg).to(device)
    opt = optimizer_for(net, cfg)
    plan = [epoch_batches(crops, rng, cfg) for _ in range(a.epochs)]
    total = sum(len(p) for p in plan)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total, 1))
    view = view_transform(cfg)
    paths = crops["processed_path"].tolist()
    losses = []
    net.train()
    for epoch, batches in enumerate(plan):
        began, running = time.perf_counter(), []
        for _, idx in batches:
            batch_paths = [paths[i] for i in idx]
            x1 = _views(batch_paths, view).to(device)
            x2 = _views(batch_paths, view).to(device)
            loss = nt_xent(net(x1), net(x2), a.temperature)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running.append(float(loss.detach().cpu()))
        losses.append(float(np.mean(running)))
        print(
            f"  adapt fold {fold} epoch {epoch + 1}/{a.epochs}: loss "
            f"{losses[-1]:.4f} ({time.perf_counter() - began:.1f} s)",
            flush=True,
        )
    path = checkpoint_path(fold, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(net.backbone.state_dict(), tmp)
    tmp.replace(path)
    record = {
        "fold": fold,
        "adaptation_ids": sorted(crops["participant_id"].astype(str).unique()),
        "n_crops": int(len(crops)),
        "n_batches_per_epoch": [len(p) for p in plan],
        "loss_per_epoch": losses,
        "device": device,
    }
    record_path(fold, cfg).write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def load_adapted(fold: int, cfg=config, device=None) -> nn.Module:
    """The fold-f adapted backbone (fc = Identity), eval mode, frozen."""
    path = checkpoint_path(fold, cfg)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run --step adapt first")
    device = resolve_device(device or cfg.adapt_v12.device)
    model = resnet18(weights=None)
    model.fc = nn.Identity()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    for param in model.parameters():
        param.requires_grad_(False)
    return model.eval().to(device)


def embed_fold(fold: int, crops: pd.DataFrame, cfg=config, device=None) -> list:
    """Embed every crop with the fold-f network; one npz per family."""
    device = resolve_device(device or cfg.adapt_v12.device)
    model = load_adapted(fold, cfg, device)
    size = cfg.adapt_v12.embed_batch_size
    written = []
    for family in FAMILIES:
        rows = crops[crops["task_family"] == family]
        if rows.empty:
            continue
        transform = get_eval_transform(cfg, family)
        paths = rows["processed_path"].tolist()
        out = np.zeros((len(paths), EMBED_DIM), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(paths), size):
                batch = []
                for p in paths[s : s + size]:
                    with Image.open(p) as img:
                        batch.append(_to_imagenet_input(transform(img.convert("L"))))
                out[s : s + len(batch)] = model(torch.stack(batch).to(device)).cpu()
        if not np.isfinite(out).all():
            raise ValueError(f"fold {fold} {family}: non-finite embeddings")
        path = embeddings_path(fold, family, cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(
            tmp,
            embeddings=out,
            participant_id=rows["participant_id"].to_numpy(dtype=str),
            cell=rows["cell"].to_numpy(dtype=str),
            fold=np.array(fold),
        )
        tmp.replace(path)
        written.append(path)
    return written


def participant_means(fold: int, cfg=config) -> dict:
    """{family: participants x 512 mean}, plus "concat" (families side by
    side, inner join), as run_baselines._embedding_sets builds v1's."""
    means = {}
    for family in FAMILIES:
        path = embeddings_path(fold, family, cfg)
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run --step embed first")
        with np.load(path, allow_pickle=False) as z:
            emb = pd.DataFrame(z["embeddings"], index=z["participant_id"].astype(str))
        means[family] = emb.groupby(level=0).mean().add_prefix(f"{family}__")
    sets = {"concat": pd.concat(list(means.values()), axis=1, join="inner")}
    sets.update(means)
    return sets
