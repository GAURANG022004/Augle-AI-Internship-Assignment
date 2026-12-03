"""COCO parsing, OpenCV preprocessing and a PyTorch ``Dataset`` (Phase 1.4 + 2.1).

Design notes
------------
* **One warp, one interpolation.**  Letterbox resize, rotation, scale, shear,
  translation and flips are composed into a single 3x3 homogeneous matrix and
  applied with one ``cv2.warpAffine`` call.  Boxes and polygons are pushed
  through the *same* matrix, so image and labels can never drift apart.
* **Pixel-centre convention.**  COCO boxes live in continuous space where
  pixel ``i`` covers ``[i, i + 1)``.  ``cv2.warpAffine`` works in index space
  where the pixel *centre* is at the integer coordinate.  Matrices are
  converted with ``M_idx = T(-0.5) @ M_cont @ T(+0.5)`` which removes the
  classic half-pixel misalignment.
* **Masks drive boxes when available.**  If an instance has polygons they are
  rasterised on the output canvas (clipping is implicit) and the box is the
  tight extent of that mask, so rotated objects do not get inflated boxes.
* **Anti-aliasing.**  Very large sources are first reduced with
  ``INTER_AREA`` and the matrix is corrected for that pre-scale.
* **Reproducibility.**  Every sample draws randomness from
  ``default_rng([seed, epoch, index])``; results do not depend on the number
  of DataLoader workers.  Call :meth:`CocoCenterNetDataset.set_epoch` before
  iterating (workers are re-created each epoch, so they see the new value).
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

LOGGER = logging.getLogger(__name__)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PAD_VALUE = (114, 114, 114)


# --------------------------------------------------------------------------- #
# Homogeneous 3x3 matrix helpers (continuous pixel-edge coordinates)
# --------------------------------------------------------------------------- #
def translation(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def scaling(sx: float, sy: Optional[float] = None) -> np.ndarray:
    sy = sx if sy is None else sy
    return np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=np.float64)


def rotation(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def shear(shx_deg: float, shy_deg: float) -> np.ndarray:
    return np.array(
        [
            [1, math.tan(math.radians(shx_deg)), 0],
            [math.tan(math.radians(shy_deg)), 1, 0],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )


def about(matrix: np.ndarray, cx: float, cy: float) -> np.ndarray:
    """Apply ``matrix`` around the point (cx, cy)."""
    return translation(cx, cy) @ matrix @ translation(-cx, -cy)


def to_cv_matrix(m_cont: np.ndarray) -> np.ndarray:
    """Convert a continuous-space matrix to the 2x3 index-space matrix cv2 needs."""
    return (translation(-0.5, -0.5) @ m_cont @ translation(0.5, 0.5))[:2]


def letterbox_matrix(width: int, height: int, size: int) -> np.ndarray:
    """Aspect-preserving resize into a ``size`` x ``size`` canvas, centred."""
    scale = min(size / width, size / height)
    dx = (size - width * scale) / 2.0
    dy = (size - height * scale) / 2.0
    return translation(dx, dy) @ scaling(scale)


def transform_points(matrix: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    homo = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    out = homo @ matrix.T
    return out[:, :2] / out[:, 2:3]


def transform_boxes(matrix: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Axis-aligned hull of the four transformed corners of each xyxy box."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(boxes) == 0:
        return boxes.astype(np.float32)
    x1, y1, x2, y2 = boxes.T
    corners = np.stack(
        [
            np.stack([x1, y1], 1),
            np.stack([x2, y1], 1),
            np.stack([x2, y2], 1),
            np.stack([x1, y2], 1),
        ],
        axis=1,
    )  # (N, 4, 2)
    flat = transform_points(matrix, corners.reshape(-1, 2)).reshape(-1, 4, 2)
    mins, maxs = flat.min(axis=1), flat.max(axis=1)
    return np.concatenate([mins, maxs], axis=1).astype(np.float32)


def polygon_area(poly: np.ndarray) -> float:
    """Shoelace area of an (n, 2) polygon."""
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def polygons_to_mask(polys: Sequence[np.ndarray], size: int) -> np.ndarray:
    """Rasterise continuous-space polygons to a ``(size, size)`` uint8 mask."""
    mask = np.zeros((size, size), dtype=np.uint8)
    for poly in polys:
        if len(poly) < 3:
            continue
        idx_pts = np.round((np.asarray(poly) - 0.5) * 16.0).astype(np.int32)
        cv2.fillPoly(mask, [idx_pts.reshape(-1, 1, 2)], 1, lineType=cv2.LINE_8, shift=4)
    return mask


def mask_to_box(mask: np.ndarray) -> Optional[np.ndarray]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)


# --------------------------------------------------------------------------- #
# COCO parsing (written from scratch, no pycocotools)
# --------------------------------------------------------------------------- #
@dataclass
class CocoIndex:
    images: Dict[int, dict]
    anns_by_image: Dict[int, List[dict]]
    categories: List[dict]
    cat_id_to_idx: Dict[int, int] = field(default_factory=dict)

    @property
    def class_names(self) -> List[str]:
        return [c["name"] for c in self.categories]


def load_coco(path: Path | str) -> CocoIndex:
    """Parse a COCO detection/segmentation file into fast lookup tables."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    for key in ("images", "annotations", "categories"):
        if key not in data:
            raise KeyError(f"COCO file {path} is missing required key '{key}'")
    categories = sorted(data["categories"], key=lambda c: c["id"])
    cat_map = {c["id"]: i for i, c in enumerate(categories)}
    images = {im["id"]: im for im in data["images"]}
    anns: Dict[int, List[dict]] = {i: [] for i in images}
    for ann in data["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        if ann["image_id"] not in anns or ann["category_id"] not in cat_map:
            LOGGER.warning("Skipping annotation %s with dangling reference", ann.get("id"))
            continue
        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            continue
        anns[ann["image_id"]].append(ann)
    return CocoIndex(images, anns, categories, cat_map)


def split_image_ids(
    ids: Sequence[int], val_fraction: float, seed: int
) -> Tuple[List[int], List[int]]:
    """Deterministic train/val split of image ids."""
    ids = sorted(ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    n_val = max(1, int(round(len(ids) * val_fraction))) if len(ids) > 1 else 0
    val = sorted(ids[i] for i in perm[:n_val])
    train = sorted(ids[i] for i in perm[n_val:])
    return train, val


# --------------------------------------------------------------------------- #
# Augmentation configuration and geometry sampling
# --------------------------------------------------------------------------- #
@dataclass
class AugConfig:
    max_rotate_deg: float = 15.0
    scale_range: Tuple[float, float] = (0.7, 1.3)
    translate_frac: float = 0.10
    max_shear_deg: float = 5.0
    hflip_p: float = 0.5
    vflip_p: float = 0.2
    hue: float = 0.015
    saturation: float = 0.5
    value: float = 0.35
    blur_p: float = 0.10
    noise_p: float = 0.10
    min_visibility: float = 0.30
    min_side_px: float = 2.0


def sample_affine(rng: np.random.Generator, cfg: AugConfig, size: int) -> np.ndarray:
    """Random affine on the output canvas, composed around its centre."""
    c = size / 2.0
    lin = (
        rotation(rng.uniform(-cfg.max_rotate_deg, cfg.max_rotate_deg))
        @ shear(
            rng.uniform(-cfg.max_shear_deg, cfg.max_shear_deg),
            rng.uniform(-cfg.max_shear_deg, cfg.max_shear_deg),
        )
        @ scaling(rng.uniform(*cfg.scale_range))
    )
    if rng.random() < cfg.hflip_p:
        lin = lin @ scaling(-1.0, 1.0)
    if rng.random() < cfg.vflip_p:
        lin = lin @ scaling(1.0, -1.0)
    shift = translation(
        rng.uniform(-cfg.translate_frac, cfg.translate_frac) * size,
        rng.uniform(-cfg.translate_frac, cfg.translate_frac) * size,
    )
    return shift @ about(lin, c, c)


def photometric_jitter(img: np.ndarray, rng: np.random.Generator, cfg: AugConfig) -> np.ndarray:
    """HSV jitter plus optional blur / sensor noise (labels are unaffected)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-cfg.hue, cfg.hue) * 179.0) % 180.0
    hsv[..., 1] *= 1.0 + rng.uniform(-cfg.saturation, cfg.saturation)
    hsv[..., 2] *= 1.0 + rng.uniform(-cfg.value, cfg.value)
    hsv[..., 1:] = np.clip(hsv[..., 1:], 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < cfg.blur_p:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    if rng.random() < cfg.noise_p:
        noise = rng.normal(0.0, rng.uniform(2.0, 8.0), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def normalize_image(img_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 HWC -> RGB float32 CHW, scaled to [0,1] then standardised."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def denormalize_to_uint8(tensor: torch.Tensor) -> np.ndarray:
    """Inverse of :func:`normalize_image` -> RGB uint8 HWC (for logging)."""
    arr = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    arr = arr * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Core transformation: image + boxes + polygons -> canvas
# --------------------------------------------------------------------------- #
@dataclass
class Sample:
    image: np.ndarray  # (S, S, 3) uint8 BGR
    boxes: np.ndarray  # (N, 4) float32 xyxy on the canvas
    labels: np.ndarray  # (N,) int64
    masks: np.ndarray  # (N, S, S) uint8, or (0, S, S) when not requested
    matrix: np.ndarray  # 3x3 original -> canvas (continuous coordinates)
    image_id: int = -1


def _presize(image: np.ndarray, max_side: int) -> Tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s >= 1.0:
        return image, np.eye(3)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    small = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    return small, scaling(nw / w, nh / h)


def transform_sample(
    image: np.ndarray,
    boxes_xyxy: np.ndarray,
    labels: np.ndarray,
    polygons: Sequence[Sequence[np.ndarray]],
    out_size: int,
    matrix_extra: Optional[np.ndarray] = None,
    cfg: Optional[AugConfig] = None,
    with_masks: bool = False,
    image_id: int = -1,
) -> Sample:
    """Warp an image and its annotations onto an ``out_size`` canvas.

    ``matrix_extra`` is an optional canvas-space matrix applied after the
    letterbox (this is where random augmentation enters).
    """
    cfg = cfg or AugConfig()
    h, w = image.shape[:2]
    m_total = (matrix_extra if matrix_extra is not None else np.eye(3)) @ letterbox_matrix(
        w, h, out_size
    )

    small, m_pre = _presize(image, max_side=2 * out_size)
    m_img = m_total @ np.linalg.inv(m_pre)
    canvas = cv2.warpAffine(
        small,
        to_cv_matrix(m_img),
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=PAD_VALUE,
    )

    boxes_unclipped = transform_boxes(m_total, boxes_xyxy)
    out_boxes, out_labels, out_masks = [], [], []
    for i, box in enumerate(boxes_unclipped):
        polys = polygons[i] if i < len(polygons) else []
        if polys:
            t_polys = [transform_points(m_total, p) for p in polys]
            mask = polygons_to_mask(t_polys, out_size)
            tight = mask_to_box(mask)
            if tight is None:
                continue
            full_area = sum(polygon_area(p) for p in t_polys)
            visibility = min(1.0, float(mask.sum()) / max(full_area, 1e-6))
            final_box = tight
        else:
            mask = None
            clipped = np.array(
                [max(box[0], 0), max(box[1], 0), min(box[2], out_size), min(box[3], out_size)],
                dtype=np.float32,
            )
            cw, ch = max(0.0, clipped[2] - clipped[0]), max(0.0, clipped[3] - clipped[1])
            full_area = max(1e-6, float((box[2] - box[0]) * (box[3] - box[1])))
            visibility = cw * ch / full_area
            final_box = clipped
        bw, bh = final_box[2] - final_box[0], final_box[3] - final_box[1]
        if visibility < cfg.min_visibility or bw < cfg.min_side_px or bh < cfg.min_side_px:
            continue
        out_boxes.append(final_box)
        out_labels.append(labels[i])
        if with_masks:
            out_masks.append(mask if mask is not None else _box_mask(final_box, out_size))

    boxes = np.asarray(out_boxes, dtype=np.float32).reshape(-1, 4)
    lab = np.asarray(out_labels, dtype=np.int64).reshape(-1)
    masks = np.stack(out_masks) if out_masks else np.zeros((0, out_size, out_size), dtype=np.uint8)
    return Sample(canvas, boxes, lab, masks, m_total, image_id)


def _box_mask(box: np.ndarray, size: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    mask[max(y1, 0) : min(y2, size), max(x1, 0) : min(x2, size)] = 1
    return mask


# --------------------------------------------------------------------------- #
# CenterNet-style target encoding
# --------------------------------------------------------------------------- #
def draw_gaussian(heatmap: np.ndarray, cx: int, cy: int, rw: int, rh: int) -> None:
    """Draw an elliptical Gaussian (peak exactly 1.0 at the centre cell) in place."""
    sx, sy = (2 * rw + 1) / 6.0, (2 * rh + 1) / 6.0
    height, width = heatmap.shape
    x0, x1 = max(0, cx - rw), min(width, cx + rw + 1)
    y0, y1 = max(0, cy - rh), min(height, cy + rh + 1)
    xs = (np.arange(x0, x1) - cx)[None, :]
    ys = (np.arange(y0, y1) - cy)[:, None]
    g = np.exp(-(xs**2 / (2 * sx**2) + ys**2 / (2 * sy**2)))
    region = heatmap[y0:y1, x0:x1]
    np.maximum(region, g, out=region)


def encode_targets(
    boxes: np.ndarray,
    labels: np.ndarray,
    img_size: int,
    stride: int,
    num_classes: int,
    max_objs: int,
    alpha: float = 0.54,
) -> Dict[str, np.ndarray]:
    """Turn canvas boxes into fixed-size dense/sparse training targets."""
    out = img_size // stride
    heat = np.zeros((num_classes, out, out), dtype=np.float32)
    ind = np.zeros(max_objs, dtype=np.int64)
    reg_mask = np.zeros(max_objs, dtype=np.float32)
    wh = np.zeros((max_objs, 2), dtype=np.float32)
    off = np.zeros((max_objs, 2), dtype=np.float32)
    box_out = np.zeros((max_objs, 4), dtype=np.float32)
    gt_boxes = np.zeros((max_objs, 4), dtype=np.float32)
    gt_labels = -np.ones(max_objs, dtype=np.int64)

    if len(boxes) > max_objs:
        LOGGER.warning("Truncating %d objects to max_objs=%d", len(boxes), max_objs)
    for k in range(min(len(boxes), max_objs)):
        b = boxes[k] / stride
        bw, bh = b[2] - b[0], b[3] - b[1]
        cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
        ix, iy = int(np.clip(math.floor(cx), 0, out - 1)), int(np.clip(math.floor(cy), 0, out - 1))
        draw_gaussian(heat[labels[k]], ix, iy, int(alpha * bw / 2), int(alpha * bh / 2))
        ind[k] = iy * out + ix
        reg_mask[k] = 1.0
        wh[k] = (bw, bh)
        off[k] = (cx - ix, cy - iy)
        box_out[k] = b
        gt_boxes[k] = boxes[k]
        gt_labels[k] = labels[k]
    return dict(
        heatmap=heat,
        ind=ind,
        reg_mask=reg_mask,
        wh=wh,
        offset=off,
        box_out=box_out,
        gt_boxes=gt_boxes,
        gt_labels=gt_labels,
    )


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class CocoCenterNetDataset(Dataset):
    """COCO -> (normalised image, CenterNet targets) with OpenCV augmentation."""

    def __init__(
        self,
        ann_file: Path | str,
        img_dir: Path | str,
        image_ids: Optional[Sequence[int]] = None,
        img_size: int = 320,
        augment: bool = False,
        seed: int = 0,
        stride: int = 4,
        max_objs: int = 100,
        aug_cfg: Optional[AugConfig] = None,
    ) -> None:
        if img_size % 32:
            raise ValueError("img_size must be a multiple of 32")
        self.coco = load_coco(ann_file)
        self.img_dir = Path(img_dir)
        ids = sorted(self.coco.images) if image_ids is None else sorted(image_ids)
        self.image_ids = ids
        self.img_size, self.augment, self.seed = img_size, augment, seed
        self.stride, self.max_objs = stride, max_objs
        self.aug_cfg = aug_cfg or AugConfig()
        self.epoch = 0

    @property
    def num_classes(self) -> int:
        return len(self.coco.categories)

    @property
    def class_names(self) -> List[str]:
        return self.coco.class_names

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.image_ids)

    def _read(self, image_id: int):
        info = self.coco.images[image_id]
        path = self.img_dir / info["file_name"]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        anns = self.coco.anns_by_image[image_id]
        boxes = np.array(
            [
                [
                    a["bbox"][0],
                    a["bbox"][1],
                    a["bbox"][0] + a["bbox"][2],
                    a["bbox"][1] + a["bbox"][3],
                ]
                for a in anns
            ],
            dtype=np.float64,
        ).reshape(-1, 4)
        labels = np.array([self.coco.cat_id_to_idx[a["category_id"]] for a in anns], dtype=np.int64)
        polys = []
        for a in anns:
            seg = a.get("segmentation")
            if isinstance(seg, list):
                polys.append(
                    [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in seg if len(p) >= 6]
                )
            else:
                polys.append([])
        return image, boxes, labels, polys

    def get_sample(self, index: int, with_masks: bool = False) -> Sample:
        """Return the transformed raw sample (uint8 image, boxes, masks)."""
        image_id = self.image_ids[index]
        image, boxes, labels, polys = self._read(image_id)
        extra = None
        if self.augment:
            rng = np.random.default_rng([self.seed, self.epoch, index])
            extra = sample_affine(rng, self.aug_cfg, self.img_size)
        sample = transform_sample(
            image, boxes, labels, polys, self.img_size, extra, self.aug_cfg, with_masks, image_id
        )
        if self.augment:
            sample.image = photometric_jitter(sample.image, rng, self.aug_cfg)
        return sample

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        sample = self.get_sample(index)
        targets = encode_targets(
            sample.boxes, sample.labels, self.img_size, self.stride, self.num_classes, self.max_objs
        )
        item = {k: torch.from_numpy(v) for k, v in targets.items()}
        item["image"] = torch.from_numpy(normalize_image(sample.image))
        item["image_id"] = torch.tensor(sample.image_id, dtype=torch.int64)
        return item


def draw_boxes(
    img_rgb: np.ndarray,
    boxes: np.ndarray,
    labels: np.ndarray,
    names: Sequence[str],
    scores: Optional[np.ndarray] = None,
    color: Tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """Draw boxes on an RGB uint8 image and return a copy."""
    out = np.ascontiguousarray(img_rgb.copy())
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
        text = names[int(labels[i])] + (f" {scores[i]:.2f}" if scores is not None else "")
        cv2.putText(out, text, (x1, max(y1 - 2, 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
    return out
