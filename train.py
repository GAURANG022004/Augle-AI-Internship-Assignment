"""Phase 2: custom CNN detector, manual training loop, experiment tracking.

Architecture (``BoardNet``): residual encoder + U-Net style decoder that
outputs a stride-4 CenterNet head (heat-map, box size, sub-cell offset).
No torchvision / pre-built backbone is used; every block is defined here.
See README "Architecture decisions" for the justification of depth, kernel
sizes and skip connections.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from collect_and_annotate import validate_coco
from dataset import (
    CocoCenterNetDataset,
    denormalize_to_uint8,
    draw_boxes,
    load_coco,
    split_image_ids,
)

LOGGER = logging.getLogger("train")


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _worker_init(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class ConvBNAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3, stride: int = 1, dilation: int = 1) -> None:
        pad = dilation * (k // 2)
        super().__init__(
            nn.Conv2d(cin, cout, k, stride, pad, dilation=dilation, bias=False),
            nn.BatchNorm2d(cout),
            nn.SiLU(inplace=True),
        )


class ResBlock(nn.Module):
    """Basic pre-activation-free residual block with an optional projection skip."""

    def __init__(self, cin: int, cout: int, stride: int = 1, dilation: int = 1) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(cin, cout, 3, stride, dilation)
        self.conv2 = nn.Sequential(
            nn.Conv2d(cout, cout, 3, 1, dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(cout),
        )
        self.skip: nn.Module = nn.Identity()
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)
            )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


def _stage(cin: int, cout: int, blocks: int, stride: int, dilation: int = 1) -> nn.Sequential:
    layers = [ResBlock(cin, cout, stride)]
    layers += [ResBlock(cout, cout, 1, dilation) for _ in range(blocks - 1)]
    return nn.Sequential(*layers)


class UpFuse(nn.Module):
    """Bilinear x2 upsample, concatenate the encoder skip, fuse with a 3x3 conv."""

    def __init__(self, c_low: int, c_skip: int, c_out: int) -> None:
        super().__init__()
        self.fuse = ConvBNAct(c_low + c_skip, c_out, 3)

    def forward(self, low: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(low, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([up, skip], dim=1))


class BoardNet(nn.Module):
    """Residual U-Net encoder/decoder with a CenterNet head (output stride 4)."""

    stride = 4

    def __init__(self, num_classes: int, width: int = 32) -> None:
        super().__init__()
        w = width
        self.stem = nn.Sequential(ConvBNAct(3, w, 5, 2), ConvBNAct(w, w, 3))  # /2
        self.enc1 = _stage(w, 2 * w, 2, 2)  # /4
        self.enc2 = _stage(2 * w, 4 * w, 2, 2)  # /8
        self.enc3 = _stage(4 * w, 8 * w, 2, 2)  # /16
        self.enc4 = _stage(8 * w, 8 * w, 2, 2, dilation=2)  # /32
        self.up3 = UpFuse(8 * w, 8 * w, 4 * w)
        self.up2 = UpFuse(4 * w, 4 * w, 2 * w)
        self.up1 = UpFuse(2 * w, 2 * w, 2 * w)
        self.head_hm = nn.Sequential(ConvBNAct(2 * w, 2 * w, 3), nn.Conv2d(2 * w, num_classes, 1))
        self.head_reg = nn.Sequential(ConvBNAct(2 * w, 2 * w, 3), nn.Conv2d(2 * w, 4, 1))
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        for m in self.modules():  # zero-init last BN of each residual branch
            if isinstance(m, ResBlock):
                nn.init.zeros_(m.conv2[1].weight)
        for head in (
            self.head_hm[-1],
            self.head_reg[-1],
        ):  # tiny final-layer weights -> sane initial outputs
            nn.init.normal_(head.weight, std=0.01)
        nn.init.constant_(self.head_hm[-1].bias, -2.19)  # prior p=0.1 stabilises focal loss start
        nn.init.zeros_(self.head_reg[-1].bias)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x.shape[-1] % 32 or x.shape[-2] % 32:
            raise ValueError("Input height/width must be multiples of 32")
        s = self.stem(x)
        e1 = self.enc1(s)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d = self.up1(self.up2(self.up3(e4, e3), e2), e1)
        return {"heatmap": self.head_hm(d), "reg": self.head_reg(d)}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def penalty_reduced_focal_loss(
    logits: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0
) -> torch.Tensor:
    """CornerNet/CenterNet focal loss, computed in float32 with log-sigmoid for stability."""
    logits = logits.float()
    prob = torch.sigmoid(logits)
    pos = target.eq(1).float()
    neg_weight = (1.0 - target).pow(beta) * (1.0 - pos)
    pos_loss = F.logsigmoid(logits) * (1.0 - prob).pow(alpha) * pos
    neg_loss = F.logsigmoid(-logits) * prob.pow(alpha) * neg_weight
    num_pos = pos.sum().clamp(min=1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos


def gather_feature(feat: torch.Tensor, ind: torch.Tensor) -> torch.Tensor:
    """feat (B,C,H,W), ind (B,K) -> (B,K,C)."""
    b, c = feat.shape[:2]
    flat = feat.reshape(b, c, -1).permute(0, 2, 1)
    return flat.gather(1, ind.unsqueeze(2).expand(-1, -1, c))


def giou_loss(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Element-wise 1 - GIoU for xyxy boxes of shape (..., 4)."""
    ix1, iy1 = torch.max(pred[..., 0], gt[..., 0]), torch.max(pred[..., 1], gt[..., 1])
    ix2, iy2 = torch.min(pred[..., 2], gt[..., 2]), torch.min(pred[..., 3], gt[..., 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    area_p = (pred[..., 2] - pred[..., 0]).clamp(min=0) * (pred[..., 3] - pred[..., 1]).clamp(min=0)
    area_g = (gt[..., 2] - gt[..., 0]).clamp(min=0) * (gt[..., 3] - gt[..., 1]).clamp(min=0)
    union = area_p + area_g - inter + eps
    iou = inter / union
    cx1, cy1 = torch.min(pred[..., 0], gt[..., 0]), torch.min(pred[..., 1], gt[..., 1])
    cx2, cy2 = torch.max(pred[..., 2], gt[..., 2]), torch.max(pred[..., 3], gt[..., 3])
    hull = (cx2 - cx1) * (cy2 - cy1) + eps
    return 1.0 - (iou - (hull - union) / hull)


def decode_regression(reg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Raw 4-channel regression -> positive sizes (softplus) and offsets in [0,1)."""
    return F.softplus(reg[:, 0:2]), torch.sigmoid(reg[:, 2:4])


class CenterLoss(nn.Module):
    """Focal heat-map loss + L1 size + L1 offset + GIoU box loss."""

    def __init__(
        self, w_hm: float = 1.0, w_wh: float = 0.1, w_off: float = 1.0, w_giou: float = 1.0
    ) -> None:
        super().__init__()
        self.w = dict(hm=w_hm, wh=w_wh, off=w_off, giou=w_giou)

    def forward(
        self, out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        reg = out["reg"].float()
        wh_map, off_map = decode_regression(reg)
        width = reg.shape[-1]
        mask = batch["reg_mask"].unsqueeze(-1)  # (B,K,1)
        n = mask.sum().clamp(min=1.0)
        wh = gather_feature(wh_map, batch["ind"])
        off = gather_feature(off_map, batch["ind"])
        l_hm = penalty_reduced_focal_loss(out["heatmap"], batch["heatmap"])
        l_wh = (F.l1_loss(wh, batch["wh"], reduction="none") * mask).sum() / n
        l_off = (F.l1_loss(off, batch["offset"], reduction="none") * mask).sum() / n

        ix = (batch["ind"] % width).float().unsqueeze(-1)
        iy = torch.div(batch["ind"], width, rounding_mode="floor").float().unsqueeze(-1)
        cx, cy = ix + off[..., 0:1], iy + off[..., 1:2]
        pred_box = torch.cat(
            [
                cx - wh[..., 0:1] / 2,
                cy - wh[..., 1:2] / 2,
                cx + wh[..., 0:1] / 2,
                cy + wh[..., 1:2] / 2,
            ],
            dim=-1,
        )
        l_giou = (giou_loss(pred_box, batch["box_out"]).unsqueeze(-1) * mask).sum() / n

        total = (
            self.w["hm"] * l_hm
            + self.w["wh"] * l_wh
            + self.w["off"] * l_off
            + self.w["giou"] * l_giou
        )
        parts = dict(hm=l_hm.item(), wh=l_wh.item(), off=l_off.item(), giou=l_giou.item())
        return total, parts


# --------------------------------------------------------------------------- #
# Decoding + metric (AP@0.5, all-point interpolation, implemented from scratch)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def decode_detections(
    out: Dict[str, torch.Tensor], stride: int, topk: int = 100, score_thr: float = 0.05
) -> List[Dict[str, np.ndarray]]:
    heat = torch.sigmoid(out["heatmap"].float())
    peaks = (F.max_pool2d(heat, 3, 1, 1) == heat).float() * heat  # 3x3 max-pool NMS
    b, c, h, w = heat.shape
    k = min(topk, c * h * w)
    scores, idx = peaks.reshape(b, -1).topk(k)
    cls = torch.div(idx, h * w, rounding_mode="floor")
    pix = idx % (h * w)
    ys = torch.div(pix, w, rounding_mode="floor").float()
    xs = (pix % w).float()
    wh_map, off_map = decode_regression(out["reg"].float())
    wh = gather_feature(wh_map, pix)
    off = gather_feature(off_map, pix)
    cx, cy = (xs + off[..., 0]) * stride, (ys + off[..., 1]) * stride
    bw, bh = wh[..., 0] * stride, wh[..., 1] * stride
    boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=-1)
    results = []
    for i in range(b):
        keep = scores[i] >= score_thr
        results.append(
            dict(
                boxes=boxes[i][keep].cpu().numpy(),
                scores=scores[i][keep].cpu().numpy(),
                labels=cls[i][keep].cpu().numpy(),
            )
        )
    return results


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_ap(
    preds: Sequence[Dict[str, np.ndarray]],
    gts: Sequence[Dict[str, np.ndarray]],
    num_classes: int,
    iou_thr: float = 0.5,
) -> Tuple[float, List[float]]:
    """Mean AP over classes that have at least one ground-truth box."""
    per_class: List[float] = []
    for c in range(num_classes):
        n_gt = sum(int((g["labels"] == c).sum()) for g in gts)
        if n_gt == 0:
            per_class.append(float("nan"))
            continue
        dets = [
            (float(p["scores"][j]), i, p["boxes"][j])
            for i, p in enumerate(preds)
            for j in np.where(p["labels"] == c)[0]
        ]
        dets.sort(key=lambda d: -d[0])
        used = [np.zeros(int((g["labels"] == c).sum()), dtype=bool) for g in gts]
        tp = np.zeros(len(dets))
        for d, (_, img_i, box) in enumerate(dets):
            gt_boxes = gts[img_i]["boxes"][gts[img_i]["labels"] == c]
            if len(gt_boxes) == 0:
                continue
            ious = iou_matrix(box[None], gt_boxes)[0]
            best = int(ious.argmax())
            if ious[best] >= iou_thr and not used[img_i][best]:
                tp[d], used[img_i][best] = 1.0, True
        ctp, cfp = np.cumsum(tp), np.cumsum(1.0 - tp)
        recall = ctp / n_gt
        precision = ctp / np.maximum(ctp + cfp, 1e-9)
        per_class.append(average_precision(recall, precision) if len(dets) else 0.0)
    return float(np.nanmean(per_class)) if not np.all(np.isnan(per_class)) else 0.0, per_class


# --------------------------------------------------------------------------- #
# Early stopping, scheduler, optimiser
# --------------------------------------------------------------------------- #
class EarlyStopping:
    """Stop when ``monitor`` has not improved by ``min_delta`` for ``patience`` epochs.

    Counting only starts after ``start_epoch`` so noisy early epochs (e.g. AP = 0)
    cannot trigger a premature stop.
    """

    def __init__(
        self, patience: int = 15, min_delta: float = 1e-4, mode: str = "min", start_epoch: int = 10
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.patience, self.min_delta, self.mode, self.start_epoch = (
            patience,
            min_delta,
            mode,
            start_epoch,
        )
        self.best: Optional[float] = None
        self.best_epoch = -1
        self.bad_epochs = 0

    def improved(self, value: float) -> bool:
        if self.best is None:
            return True
        delta = self.best - value if self.mode == "min" else value - self.best
        return delta > self.min_delta

    def step(self, value: float, epoch: int) -> Tuple[bool, bool]:
        """Return ``(is_best, should_stop)``."""
        is_best = self.improved(value)
        if is_best:
            self.best, self.best_epoch, self.bad_epochs = value, epoch, 0
        elif epoch >= self.start_epoch:
            self.bad_epochs += 1
        return is_best, self.bad_epochs >= self.patience


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def build_scheduler(optimizer: torch.optim.Optimizer, epochs: int, warmup: int, lr: float):
    """Linear warm-up followed by cosine annealing, stepped once per epoch."""
    warmup = min(warmup, max(epochs - 1, 0))
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs - warmup, 1), eta_min=lr * 0.01
    )
    if warmup == 0:
        return cosine
    warm = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup
    )
    return torch.optim.lr_scheduler.SequentialLR(optimizer, [warm, cosine], milestones=[warmup])


# --------------------------------------------------------------------------- #
# Experiment tracking
# --------------------------------------------------------------------------- #
class ExperimentLogger:
    """Thin wrapper over TensorBoard and/or Weights & Biases."""

    def __init__(self, backend: str, run_dir: Path, config: dict, project: str, name: str) -> None:
        self.tb = self.wandb = None
        if backend in ("tensorboard", "both"):
            from torch.utils.tensorboard import SummaryWriter

            self.tb = SummaryWriter(str(run_dir / "tb"))
        if backend in ("wandb", "both"):
            import wandb

            wandb.init(project=project, name=name, config=config, dir=str(run_dir))
            self.wandb = wandb

    def scalars(self, step: int, values: Dict[str, float]) -> None:
        if self.tb:
            for k, v in values.items():
                self.tb.add_scalar(k, v, step)
        if self.wandb:
            self.wandb.log({**values, "epoch": step}, step=step)

    def images(self, step: int, tag: str, imgs: Sequence[np.ndarray]) -> None:
        if not imgs:
            return
        if self.tb:
            self.tb.add_images(tag, np.stack(imgs), step, dataformats="NHWC")
        if self.wandb:
            self.wandb.log({tag: [self.wandb.Image(i) for i in imgs]}, step=step)

    def close(self) -> None:
        if self.tb:
            self.tb.close()
        if self.wandb:
            self.wandb.finish()


# --------------------------------------------------------------------------- #
# Train / validate
# --------------------------------------------------------------------------- #
def to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def train_one_epoch(
    model, loader, criterion, optimizer, scaler, device, amp, grad_clip
) -> Dict[str, float]:
    model.train()
    sums: Dict[str, float] = {}
    n_batches = 0
    for batch in loader:
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(batch["image"])
        loss, parts = criterion(out, batch)
        if not torch.isfinite(loss):
            LOGGER.warning("Non-finite loss, skipping batch")
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        parts.update(total=loss.item(), grad_norm=float(gnorm))
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v
        n_batches += 1
    return {k: v / max(n_batches, 1) for k, v in sums.items()}


@torch.no_grad()
def validate(model, loader, criterion, device, num_classes, stride, amp=False) -> Dict[str, float]:
    model.eval()
    total, n_batches = 0.0, 0
    preds, gts = [], []
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(batch["image"])
        loss, _ = criterion(out, batch)
        total += loss.item()
        n_batches += 1
        preds.extend(decode_detections(out, stride))
        for lab, box in zip(batch["gt_labels"].cpu().numpy(), batch["gt_boxes"].cpu().numpy()):
            valid = lab >= 0
            gts.append(dict(boxes=box[valid], labels=lab[valid]))
    map50, per_class = evaluate_ap(preds, gts, num_classes)
    return {
        "loss": total / max(n_batches, 1),
        "map50": map50,
        **{f"ap50_class{c}": (0.0 if np.isnan(a) else a) for c, a in enumerate(per_class)},
    }


@torch.no_grad()
def log_epoch_images(
    logger: ExperimentLogger, epoch: int, model, train_ds, val_ds, device, n: int = 4
) -> None:
    """Augmented training samples (with GT) and validation predictions at each epoch."""
    names = train_ds.class_names
    aug_imgs = []
    for i in range(min(n, len(train_ds))):
        item = train_ds[i]
        sample = train_ds.get_sample(i)  # same RNG key -> same augmentation
        rgb = denormalize_to_uint8(item["image"])
        aug_imgs.append(draw_boxes(rgb, sample.boxes, sample.labels, names))
    logger.images(epoch, "samples/train_augmented_with_gt", aug_imgs)

    model.eval()
    pred_imgs = []
    for i in range(min(n, len(val_ds))):
        item = val_ds[i]
        out = model(item["image"].unsqueeze(0).to(device))
        det = decode_detections(out, model.stride, topk=50, score_thr=0.3)[0]
        rgb = denormalize_to_uint8(item["image"])
        valid = item["gt_labels"].numpy() >= 0
        rgb = draw_boxes(
            rgb,
            item["gt_boxes"].numpy()[valid],
            item["gt_labels"].numpy()[valid],
            names,
            color=(0, 255, 0),
        )
        pred_imgs.append(
            draw_boxes(rgb, det["boxes"], det["labels"], names, det["scores"], color=(255, 0, 0))
        )
    logger.images(epoch, "samples/val_pred_red_gt_green", pred_imgs)


@dataclass
class TrainConfig:
    ann: str = "data/annotations.json"
    img_dir: str = "data/images"
    out: str = "runs"
    name: str = "boardnet"
    epochs: int = 100
    batch_size: int = 16
    lr: float = 2e-3
    weight_decay: float = 1e-2
    warmup_epochs: int = 3
    grad_clip: float = 10.0
    img_size: int = 320
    width: int = 32
    val_fraction: float = 0.2
    seed: int = 42
    workers: int = 2
    patience: int = 15
    es_start_epoch: int = 10
    monitor: str = "val_loss"
    logger: str = "tensorboard"
    wandb_project: str = "augle-ai-intern"
    amp: bool = False
    device: str = "auto"
    log_images_every: int = 1


def run_training(cfg: TrainConfig) -> Dict[str, object]:
    seed_everything(cfg.seed)
    device = torch.device(
        "cuda"
        if cfg.device == "auto" and torch.cuda.is_available()
        else ("cpu" if cfg.device == "auto" else cfg.device)
    )
    amp = cfg.amp and device.type == "cuda"
    run_dir = Path(cfg.out) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)

    errors = validate_coco(cfg.ann, cfg.img_dir, check_files=True, raise_on_error=False)
    if errors:
        raise SystemExit("COCO validation failed:\n  " + "\n  ".join(errors[:20]))

    index = load_coco(cfg.ann)
    train_ids, val_ids = split_image_ids(list(index.images), cfg.val_fraction, cfg.seed)
    (run_dir / "split.json").write_text(json.dumps({"train": train_ids, "val": val_ids}))
    train_ds = CocoCenterNetDataset(
        cfg.ann, cfg.img_dir, train_ids, cfg.img_size, augment=True, seed=cfg.seed
    )
    val_ds = CocoCenterNetDataset(
        cfg.ann, cfg.img_dir, val_ids, cfg.img_size, augment=False, seed=cfg.seed
    )
    gen = torch.Generator()
    gen.manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_ds,
        cfg.batch_size,
        shuffle=True,
        num_workers=cfg.workers,
        drop_last=len(train_ds) > cfg.batch_size,
        generator=gen,
        worker_init_fn=_worker_init,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        cfg.batch_size,
        shuffle=False,
        num_workers=cfg.workers,
        worker_init_fn=_worker_init,
        pin_memory=device.type == "cuda",
    )

    model = BoardNet(train_ds.num_classes, cfg.width).to(device)
    criterion = CenterLoss()
    optimizer = build_optimizer(model, cfg.lr, cfg.weight_decay)
    scheduler = build_scheduler(optimizer, cfg.epochs, cfg.warmup_epochs, cfg.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    stopper = EarlyStopping(
        cfg.patience, 1e-4, "min" if cfg.monitor == "val_loss" else "max", cfg.es_start_epoch
    )
    logger = ExperimentLogger(cfg.logger, run_dir, asdict(cfg), cfg.wandb_project, cfg.name)

    LOGGER.info(
        "device=%s params=%.2fM train=%d val=%d classes=%s",
        device,
        count_parameters(model) / 1e6,
        len(train_ds),
        len(val_ds),
        train_ds.class_names,
    )
    history: List[Dict[str, float]] = []
    best_path = run_dir / "best.pt"
    stopped_early = False
    t0 = time.time()
    for epoch in range(cfg.epochs):
        train_ds.set_epoch(epoch)
        tr = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, amp, cfg.grad_clip
        )
        va = validate(model, val_loader, criterion, device, train_ds.num_classes, model.stride, amp)
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()
        record = {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": tr["total"],
            "val_loss": va["loss"],
            "val_map50": va["map50"],
            **{f"train_{k}": v for k, v in tr.items() if k != "total"},
            **{k: v for k, v in va.items() if k.startswith("ap50_class")},
            "elapsed_s": time.time() - t0,
        }
        history.append(record)
        logger.scalars(
            epoch,
            {
                f"{'loss' if k.endswith('loss') else 'metric'}/{k}": v
                for k, v in record.items()
                if k != "epoch"
            },
        )
        if cfg.log_images_every and epoch % cfg.log_images_every == 0:
            log_epoch_images(logger, epoch, model, train_ds, val_ds, device)

        value = record[cfg.monitor]
        is_best, stop = stopper.step(value, epoch)
        if is_best:
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "config": asdict(cfg),
                    "class_names": train_ds.class_names,
                },
                best_path,
            )
        LOGGER.info(
            "epoch %03d | lr %.2e | train %.4f | val %.4f | mAP50 %.4f%s",
            epoch,
            lr_now,
            tr["total"],
            va["loss"],
            va["map50"],
            "  *best*" if is_best else "",
        )
        (run_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "config": asdict(cfg),
                    "class_names": train_ds.class_names,
                    "monitor": cfg.monitor,
                    "best_epoch": stopper.best_epoch,
                    "stopped_early": stop,
                    "history": history,
                },
                indent=2,
            )
        )
        if stop:
            stopped_early = True
            LOGGER.info("Early stopping at epoch %d (best epoch %d)", epoch, stopper.best_epoch)
            break

    summary = {
        "best_epoch": stopper.best_epoch,
        "best_value": stopper.best,
        "stopped_early": stopped_early,
        "epochs_run": len(history),
        "checkpoint": str(best_path),
    }
    logger.close()
    LOGGER.info("Done: %s", summary)
    return summary


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    defaults = TrainConfig()
    for key, val in asdict(defaults).items():
        flag = "--" + key.replace("_", "-")
        if isinstance(val, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=val)
        else:
            parser.add_argument(flag, type=type(val), default=val)
    return TrainConfig(**vars(parser.parse_args()))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_training(parse_args())
