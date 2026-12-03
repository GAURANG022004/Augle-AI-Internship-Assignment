"""Phase 3: agentic RAG data auditor over the COCO file and training metrics.

Pipeline
--------
1. **Ingest** - the COCO JSON and ``metrics.json`` are split into *semantic*
   chunks (dataset summary, one chunk per category, groups of images with their
   boxes, per-epoch training windows, training summary) so every chunk is a
   self-contained, citable unit.
2. **Embed + store** - chunks are embedded (sentence-transformers by default,
   a dependency-free hashing embedder for offline use) and stored in ChromaDB.
3. **Retrieve** - every question is embedded, the top-k chunks are injected into
   the prompt with their ids, and the model must cite them.
4. **Act** - the LLM can call deterministic Python tools that parse the raw JSON
   and compute exact numbers (areas, class balance, anomalies, training
   diagnostics).  Numbers therefore come from code, never from the model.

Providers: ``anthropic`` (default) or ``openai`` (also any OpenAI-compatible
endpoint through ``--base-url``, e.g. Groq or a local Ollama server).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

LOGGER = logging.getLogger("llm_auditor")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _py(obj: Any) -> Any:
    """Recursively convert numpy types so results are JSON serialisable."""
    if isinstance(obj, dict):
        return {str(k): _py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_py(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return _py(obj.tolist())
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def polygon_area_flat(flat: Sequence[float]) -> float:
    """Shoelace area of a flat ``[x1, y1, x2, y2, ...]`` polygon."""
    pts = np.asarray(flat, dtype=np.float64).reshape(-1, 2)
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _quantiles(values: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return {}
    q = np.percentile(a, [5, 25, 50, 75, 95])
    return {
        "min": a.min(),
        "p5": q[0],
        "p25": q[1],
        "median": q[2],
        "mean": a.mean(),
        "p75": q[3],
        "p95": q[4],
        "max": a.max(),
    }


# --------------------------------------------------------------------------- #
# Deterministic audit tools (what the LLM can call)
# --------------------------------------------------------------------------- #
class DatasetTools:
    """Pure-Python analytics over the raw COCO dict and the metrics log."""

    def __init__(self, coco: dict, metrics: Optional[dict] = None) -> None:
        self.coco, self.metrics = coco, metrics
        self.images = {im["id"]: im for im in coco["images"]}
        self.cats = {c["id"]: c["name"] for c in coco["categories"]}
        self.anns = coco["annotations"]

    # -- internals ---------------------------------------------------------- #
    def _cat_id(self, name: Optional[str]) -> Optional[int]:
        if name is None:
            return None
        for cid, cname in self.cats.items():
            if cname.lower() == name.lower():
                return cid
        raise ValueError(f"unknown category '{name}'; valid: {sorted(self.cats.values())}")

    def _select(self, category: Optional[str]) -> List[dict]:
        cid = self._cat_id(category)
        return [a for a in self.anns if cid is None or a["category_id"] == cid]

    def _rel_area(self, ann: dict) -> float:
        im = self.images[ann["image_id"]]
        return ann["bbox"][2] * ann["bbox"][3] / (im["width"] * im["height"])

    def _brief(self, ann: dict) -> dict:
        im = self.images[ann["image_id"]]
        return {
            "annotation_id": ann["id"],
            "image": im["file_name"],
            "category": self.cats[ann["category_id"]],
            "bbox_xywh": [round(v, 1) for v in ann["bbox"]],
            "bbox_area_px": round(ann["bbox"][2] * ann["bbox"][3], 1),
            "rel_area": round(self._rel_area(ann), 6),
        }

    # -- tools -------------------------------------------------------------- #
    def dataset_overview(self) -> dict:
        counts = [0] * len(self.images)
        index = {iid: n for n, iid in enumerate(self.images)}
        for a in self.anns:
            counts[index[a["image_id"]]] += 1
        widths = [im["width"] for im in self.images.values()]
        heights = [im["height"] for im in self.images.values()]
        with_seg = sum(
            1 for a in self.anns if isinstance(a.get("segmentation"), list) and a["segmentation"]
        )
        return _py(
            {
                "num_images": len(self.images),
                "num_annotations": len(self.anns),
                "num_categories": len(self.cats),
                "categories": list(self.cats.values()),
                "annotations_per_image": _quantiles(counts),
                "images_without_annotations": int(sum(1 for c in counts if c == 0)),
                "image_width_range": [min(widths), max(widths)],
                "image_height_range": [min(heights), max(heights)],
                "fraction_with_segmentation": with_seg / max(len(self.anns), 1),
            }
        )

    def class_distribution(self, imbalance_threshold: float = 3.0) -> dict:
        counts = {cid: 0 for cid in self.cats}
        img_sets: Dict[int, set] = {cid: set() for cid in self.cats}
        for a in self.anns:
            counts[a["category_id"]] += 1
            img_sets[a["category_id"]].add(a["image_id"])
        total = max(sum(counts.values()), 1)
        k = len(counts)
        nonzero = [v for v in counts.values() if v > 0]
        ratio = (max(nonzero) / min(nonzero)) if nonzero else None
        probs = np.array([v / total for v in counts.values()])
        entropy = (
            float(-(probs[probs > 0] * np.log(probs[probs > 0])).sum() / math.log(k))
            if k > 1
            else 1.0
        )
        inv = np.array([1.0 / v if v else 0.0 for v in counts.values()])
        weights = inv / inv[inv > 0].mean() if nonzero else inv
        missing = [self.cats[cid] for cid, n in counts.items() if n == 0]
        rows = {
            self.cats[cid]: {
                "count": n,
                "share": round(n / total, 4),
                "images_containing": len(img_sets[cid]),
            }
            for cid, n in counts.items()
        }
        minority = [self.cats[cid] for cid, n in counts.items() if n / total < 0.5 / k]
        return _py(
            {
                "per_class": rows,
                "imbalance_ratio_max_over_min": ratio if not missing else None,
                "classes_without_annotations": missing,
                "normalized_entropy_1_is_balanced": entropy,
                "is_imbalanced": bool(missing or (ratio and ratio > imbalance_threshold)),
                "imbalance_threshold": imbalance_threshold,
                "minority_classes_below_half_uniform_share": minority,
                "suggested_inverse_frequency_loss_weights": {
                    self.cats[c]: round(float(w), 3) for c, w in zip(counts, weights)
                },
            }
        )

    def bbox_area_stats(self, category: Optional[str] = None) -> dict:
        anns = self._select(category)
        areas = [a["bbox"][2] * a["bbox"][3] for a in anns]
        rel = [self._rel_area(a) for a in anns]
        return _py(
            {
                "category": category or "ALL",
                "n": len(anns),
                "bbox_area_px": _quantiles(areas),
                "relative_area_of_image": _quantiles(rel),
            }
        )

    def find_small_boxes(
        self,
        category: Optional[str] = None,
        max_rel_area: float = 0.0005,
        min_side_px: float = 8.0,
        top_n: int = 8,
    ) -> dict:
        """Boxes that are tiny relative to their image or have a very short side."""
        anns = self._select(category)
        flagged = []
        for a in anns:
            w, h = a["bbox"][2], a["bbox"][3]
            reasons = []
            if self._rel_area(a) < max_rel_area:
                reasons.append(f"rel_area<{max_rel_area}")
            if min(w, h) < min_side_px:
                reasons.append(f"min_side<{min_side_px}px")
            if reasons:
                flagged.append((self._rel_area(a), a, reasons))
        flagged.sort(key=lambda t: t[0])
        by_cat: Dict[str, int] = {}
        for _, a, _ in flagged:
            by_cat[self.cats[a["category_id"]]] = by_cat.get(self.cats[a["category_id"]], 0) + 1
        return _py(
            {
                "category": category or "ALL",
                "annotations_checked": len(anns),
                "flagged": len(flagged),
                "flagged_fraction": len(flagged) / max(len(anns), 1),
                "criteria": {"max_rel_area": max_rel_area, "min_side_px": min_side_px},
                "flagged_by_category": by_cat,
                "smallest_examples": [
                    {**self._brief(a), "reasons": r} for _, a, r in flagged[:top_n]
                ],
            }
        )

    def find_annotation_issues(
        self, top_n: int = 5, max_aspect: float = 15.0, dup_iou: float = 0.95
    ) -> dict:
        oob, aspect, degenerate = [], [], []
        for a in self.anns:
            x, y, w, h = a["bbox"]
            im = self.images[a["image_id"]]
            if x < -1 or y < -1 or x + w > im["width"] + 1 or y + h > im["height"] + 1:
                oob.append(a)
            if w <= 0 or h <= 0:
                degenerate.append(a)
            elif max(w / h, h / w) > max_aspect:
                aspect.append(a)
        by_img: Dict[Tuple[int, int], List[dict]] = {}
        for a in self.anns:
            by_img.setdefault((a["image_id"], a["category_id"]), []).append(a)
        dups = []
        for group in by_img.values():
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    if self._iou(group[i]["bbox"], group[j]["bbox"]) >= dup_iou:
                        dups.append((group[i], group[j]))
        annotated = {a["image_id"] for a in self.anns}
        empty = [im["file_name"] for iid, im in self.images.items() if iid not in annotated]
        return _py(
            {
                "out_of_bounds": len(oob),
                "degenerate_size": len(degenerate),
                "extreme_aspect_ratio": len(aspect),
                "near_duplicate_pairs": len(dups),
                "images_without_annotations": len(empty),
                "examples": {
                    "out_of_bounds": [self._brief(a) for a in oob[:top_n]],
                    "extreme_aspect_ratio": [self._brief(a) for a in aspect[:top_n]],
                    "near_duplicates": [[p[0]["id"], p[1]["id"]] for p in dups[:top_n]],
                    "empty_images": empty[:top_n],
                },
            }
        )

    @staticmethod
    def _iou(a: Sequence[float], b: Sequence[float]) -> float:
        ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
        iw, ih = min(ax2, bx2) - max(a[0], b[0]), min(ay2, by2) - max(a[1], b[1])
        inter = max(iw, 0) * max(ih, 0)
        return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)

    def verify_area_fields(self, tolerance: float = 0.25, top_n: int = 5) -> dict:
        """Compare stored COCO ``area`` with polygon (shoelace) area or bbox area."""
        bad, errs = [], []
        for a in self.anns:
            seg = a.get("segmentation")
            if isinstance(seg, list) and seg:
                ref, source = sum(polygon_area_flat(p) for p in seg), "polygon"
            else:
                ref, source = a["bbox"][2] * a["bbox"][3], "bbox"
            rel_err = abs(a["area"] - ref) / max(ref, 1e-9)
            errs.append(rel_err)
            if rel_err > tolerance:
                bad.append(
                    {
                        **self._brief(a),
                        "stored_area": a["area"],
                        "recomputed_area": round(ref, 2),
                        "reference": source,
                        "relative_error": round(rel_err, 3),
                    }
                )
        bad.sort(key=lambda d: -d["relative_error"])
        return _py(
            {
                "checked": len(self.anns),
                "tolerance": tolerance,
                "mismatches": len(bad),
                "median_relative_error": float(np.median(errs)) if errs else None,
                "worst_examples": bad[:top_n],
            }
        )

    def analyze_training(self) -> dict:
        if not self.metrics or not self.metrics.get("history"):
            return {"error": "no training metrics were ingested"}
        h = self.metrics["history"]
        tl = np.array([e["train_loss"] for e in h])
        vl = np.array([e["val_loss"] for e in h])
        mp = np.array([e.get("val_map50", np.nan) for e in h])
        best_l, best_m = int(vl.argmin()), (
            int(np.nanargmax(mp)) if not np.all(np.isnan(mp)) else None
        )
        tail = min(5, len(h))
        slope = lambda y: float(np.polyfit(np.arange(tail), y[-tail:], 1)[0]) if tail > 1 else 0.0
        gap = float(vl[-1] - tl[-1])
        overfit = bool(len(h) - 1 - best_l >= 5 and slope(vl) > 0 and slope(tl) < 0)
        last = h[-1]
        return _py(
            {
                "epochs_run": len(h),
                "stopped_early": self.metrics.get("stopped_early"),
                "monitor": self.metrics.get("monitor"),
                "best_val_loss": {"epoch": best_l, "value": vl[best_l]},
                "best_val_map50": (
                    {"epoch": best_m, "value": mp[best_m]} if best_m is not None else None
                ),
                "final": {
                    "train_loss": tl[-1],
                    "val_loss": vl[-1],
                    "val_map50": mp[-1],
                    "lr": last.get("lr"),
                },
                "final_generalisation_gap_val_minus_train": gap,
                "recent_slope_val_loss_per_epoch": slope(vl),
                "recent_slope_train_loss_per_epoch": slope(tl),
                "overfitting_signal": overfit,
                "epochs_since_best_val_loss": len(h) - 1 - best_l,
                "map50_gain_last_10_epochs": (
                    float(np.nanmax(mp[-10:]) - np.nanmax(mp[:-10])) if len(mp) > 10 else None
                ),
                "final_per_class_ap50": {
                    k: v for k, v in last.items() if k.startswith("ap50_class")
                },
            }
        )


TOOL_SPECS: List[Dict[str, Any]] = [
    {
        "name": "dataset_overview",
        "description": "Counts of images/annotations/categories, annotations-per-image stats, image sizes, segmentation coverage.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "class_distribution",
        "description": "Exact per-class counts and shares, imbalance ratio (max/min), normalised entropy, minority classes and inverse-frequency loss weights.",
        "parameters": {
            "type": "object",
            "properties": {
                "imbalance_threshold": {
                    "type": "number",
                    "description": "Ratio above which the dataset is called imbalanced (default 3).",
                }
            },
        },
    },
    {
        "name": "bbox_area_stats",
        "description": "Percentile statistics of bounding-box area (pixels and fraction of image), optionally for one category.",
        "parameters": {"type": "object", "properties": {"category": {"type": "string"}}},
    },
    {
        "name": "find_small_boxes",
        "description": "Compute areas from the JSON and list suspiciously small bounding boxes (tiny relative area or very short side).",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {"type": "string"},
                "max_rel_area": {
                    "type": "number",
                    "description": "Fraction of image area (default 0.0005).",
                },
                "min_side_px": {"type": "number"},
                "top_n": {"type": "integer"},
            },
        },
    },
    {
        "name": "find_annotation_issues",
        "description": "Out-of-bounds boxes, degenerate sizes, extreme aspect ratios, near-duplicate boxes and un-annotated images.",
        "parameters": {
            "type": "object",
            "properties": {
                "top_n": {"type": "integer"},
                "max_aspect": {"type": "number"},
                "dup_iou": {"type": "number"},
            },
        },
    },
    {
        "name": "verify_area_fields",
        "description": "Recompute each annotation's area (polygon shoelace or bbox) and compare with the stored COCO 'area' field.",
        "parameters": {
            "type": "object",
            "properties": {
                "tolerance": {
                    "type": "number",
                    "description": "Relative error tolerated (default 0.25).",
                },
                "top_n": {"type": "integer"},
            },
        },
    },
    {
        "name": "analyze_training",
        "description": "Diagnose the training log: best epochs, generalisation gap, loss slopes, overfitting signal, plateau and per-class AP.",
        "parameters": {"type": "object", "properties": {}},
    },
]


def execute_tool(tools: DatasetTools, name: str, arguments: Dict[str, Any]) -> Any:
    if name not in {t["name"] for t in TOOL_SPECS}:
        return {"error": f"unknown tool '{name}'"}
    try:
        return getattr(tools, name)(**(arguments or {}))
    except Exception as exc:  # surfaced to the model so it can self-correct
        return {"error": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    id: str
    text: str
    meta: Dict[str, Any] = field(default_factory=dict)


def build_chunks(
    coco: dict,
    metrics: Optional[dict] = None,
    images_per_chunk: int = 6,
    epochs_per_chunk: int = 5,
    max_anns_per_image: int = 25,
) -> List[Chunk]:
    tools = DatasetTools(coco, metrics)
    cats = tools.cats
    chunks: List[Chunk] = []
    ov = tools.dataset_overview()
    chunks.append(
        Chunk(
            "summary",
            (
                f"DATASET SUMMARY: {ov['num_images']} images, {ov['num_annotations']} annotations, "
                f"{ov['num_categories']} categories ({', '.join(ov['categories'])}). Annotations per image: "
                f"median {ov['annotations_per_image'].get('median')}, max {ov['annotations_per_image'].get('max')}. "
                f"Images without annotations: {ov['images_without_annotations']}. Image width range {ov['image_width_range']}, "
                f"height range {ov['image_height_range']}. Segmentation coverage {ov['fraction_with_segmentation']:.1%}. "
                f"Description: {coco.get('info', {}).get('description', 'n/a')}."
            ),
            {"kind": "summary"},
        )
    )

    for cid, name in cats.items():
        st = tools.bbox_area_stats(name)
        n = st["n"]
        area = st["bbox_area_px"]
        rel = st["relative_area_of_image"]
        text = (
            f"CATEGORY '{name}' (id {cid}): {n} annotations "
            f"({n / max(len(coco['annotations']), 1):.1%} of all). "
        )
        if n:
            text += (
                f"bbox area px: min {area['min']:.0f}, median {area['median']:.0f}, mean {area['mean']:.0f}, "
                f"max {area['max']:.0f}; relative area of image: median {rel['median']:.4f}, p5 {rel['p5']:.5f}."
            )
        chunks.append(Chunk(f"category::{name}", text, {"kind": "category", "category": name}))

    by_image: Dict[int, List[dict]] = {}
    for a in coco["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    ims = sorted(coco["images"], key=lambda i: i["id"])
    for start in range(0, len(ims), images_per_chunk):
        group = ims[start : start + images_per_chunk]
        lines = []
        for im in group:
            anns = by_image.get(im["id"], [])
            items = "; ".join(
                f"{cats[a['category_id']]} bbox={[round(v) for v in a['bbox']]} area={a['area']:.0f}"
                for a in anns[:max_anns_per_image]
            )
            more = (
                f" (+{len(anns) - max_anns_per_image} more)"
                if len(anns) > max_anns_per_image
                else ""
            )
            lines.append(
                f"image {im['id']} {im['file_name']} {im['width']}x{im['height']} "
                f"[{len(anns)} annotations]: {items}{more}"
            )
        chunks.append(
            Chunk(
                f"images::{group[0]['id']}-{group[-1]['id']}",
                "ANNOTATIONS\n" + "\n".join(lines),
                {"kind": "images", "first_image_id": group[0]["id"]},
            )
        )

    if metrics and metrics.get("history"):
        cfg = metrics.get("config", {})
        keep = {
            k: cfg[k]
            for k in ("epochs", "batch_size", "lr", "img_size", "seed", "patience", "monitor")
            if k in cfg
        }
        chunks.append(
            Chunk("metrics::config", f"TRAINING CONFIG: {json.dumps(keep)}", {"kind": "metrics"})
        )
        hist = metrics["history"]
        for start in range(0, len(hist), epochs_per_chunk):
            rows = []
            for e in hist[start : start + epochs_per_chunk]:
                ap = ", ".join(
                    f"{k.replace('ap50_', '')}={v:.3f}"
                    for k, v in e.items()
                    if k.startswith("ap50_class")
                )
                rows.append(
                    f"epoch {e['epoch']}: lr={e.get('lr', float('nan')):.2e} train_loss={e['train_loss']:.4f} "
                    f"val_loss={e['val_loss']:.4f} val_map50={e.get('val_map50', float('nan')):.4f} [{ap}]"
                )
            chunks.append(
                Chunk(
                    f"metrics::epochs_{hist[start]['epoch']}-{hist[min(start + epochs_per_chunk, len(hist)) - 1]['epoch']}",
                    "TRAINING LOG\n" + "\n".join(rows),
                    {"kind": "metrics"},
                )
            )
        tr = tools.analyze_training()
        chunks.append(
            Chunk(
                "metrics::summary",
                "TRAINING SUMMARY: " + json.dumps(tr, default=str),
                {"kind": "metrics"},
            )
        )
    return chunks


# --------------------------------------------------------------------------- #
# Embedders and vector store
# --------------------------------------------------------------------------- #
class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.name = model
        self.model = SentenceTransformer(model)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        )


class HashingEmbedder:
    """Dependency-free lexical embedder: signed feature hashing with IDF weights.

    Call :meth:`fit` on the corpus first (done by ``load_auditor``) so common
    tokens are down-weighted. Purely numeric tokens are ignored.
    """

    def __init__(self, dim: int = 1024) -> None:
        self.dim, self.name = dim, f"hashing-{dim}"
        self.idf: Dict[str, float] = {}

    @staticmethod
    def _features(text: str) -> List[str]:
        toks = [t for t in re.findall(r"[a-z_]+", text.lower()) if len(t) > 1]
        return toks + [a + "_" + b for a, b in zip(toks, toks[1:])]

    def fit(self, texts: Sequence[str]) -> "HashingEmbedder":
        df: Dict[str, int] = {}
        for t in texts:
            for f in set(self._features(t)):
                df[f] = df.get(f, 0) + 1
        n = len(texts)
        self.idf = {f: math.log((1 + n) / (1 + c)) + 1.0 for f, c in df.items()}
        return self

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tf: Dict[str, int] = {}
            for f in self._features(text):
                tf[f] = tf.get(f, 0) + 1
            for f, c in tf.items():
                h = zlib.crc32(f.encode())
                weight = (1.0 + math.log(c)) * self.idf.get(f, 1.0)
                out[i, h % self.dim] += weight if (h >> 31) & 1 else -weight
            norm = np.linalg.norm(out[i])
            out[i] /= norm if norm else 1.0
        return out


class VectorStore:
    """ChromaDB collection with cosine distance and pre-computed embeddings."""

    def __init__(self, path: Path | str, collection: str = "audit") -> None:
        import chromadb
        from chromadb.config import Settings

        self.client = chromadb.PersistentClient(
            path=str(path), settings=Settings(anonymized_telemetry=False)
        )
        self.collection_name = collection
        self.col = None

    def rebuild(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.col = self.client.create_collection(
            self.collection_name, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )
        self.col.add(
            ids=[c.id for c in chunks],
            embeddings=embeddings.astype(np.float32).tolist(),
            documents=[c.text for c in chunks],
            metadatas=[c.meta or {"kind": "other"} for c in chunks],
        )

    def query(self, embedding: np.ndarray, k: int) -> List[Tuple[str, str, float]]:
        res = self.col.query(
            query_embeddings=[embedding.astype(np.float32).tolist()],
            n_results=min(k, self.col.count()),
            include=["documents", "distances"],
        )
        return list(zip(res["ids"][0], res["documents"][0], res["distances"][0]))


# --------------------------------------------------------------------------- #
# LLM backends with native tool calling
# --------------------------------------------------------------------------- #
@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class Turn:
    text: str
    tool_calls: List[ToolCall]
    raw: Any = None


class AnthropicBackend:
    def __init__(self, model: str, **_: Any) -> None:
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model

    def complete(self, system: str, messages: List[dict], specs: Sequence[dict]) -> Turn:
        tools = [
            {"name": s["name"], "description": s["description"], "input_schema": s["parameters"]}
            for s in specs
        ]
        resp = self.client.messages.create(
            model=self.model, max_tokens=1500, system=system, tools=tools, messages=messages
        )
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [
            ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"
        ]
        return Turn(text, calls, resp.content)

    def assistant_message(self, turn: Turn) -> dict:
        return {"role": "assistant", "content": turn.raw}

    def tool_result_messages(self, results: Sequence[Tuple[ToolCall, str]]) -> List[dict]:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": c.id, "content": r} for c, r in results
                ],
            }
        ]


class OpenAIBackend:
    def __init__(self, model: str, base_url: Optional[str] = None, **_: Any) -> None:
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url) if base_url else OpenAI()
        self.model = model

    def complete(self, system: str, messages: List[dict], specs: Sequence[dict]) -> Turn:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": s["name"],
                    "description": s["description"],
                    "parameters": s["parameters"],
                },
            }
            for s in specs
        ]
        resp = self.client.chat.completions.create(
            model=self.model,
            tools=tools,
            temperature=0,
            messages=[{"role": "system", "content": system}] + messages,
        )
        msg = resp.choices[0].message
        calls = [
            ToolCall(c.id, c.function.name, json.loads(c.function.arguments or "{}"))
            for c in (msg.tool_calls or [])
        ]
        return Turn(msg.content or "", calls, msg)

    def assistant_message(self, turn: Turn) -> dict:
        msg = {"role": "assistant", "content": turn.text or None}
        if turn.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in turn.tool_calls
            ]
        return msg

    def tool_result_messages(self, results: Sequence[Tuple[ToolCall, str]]) -> List[dict]:
        return [{"role": "tool", "tool_call_id": c.id, "content": r} for c, r in results]



GEMINI_DEFAULT_MODEL = "gemini-3.1-flash-lite"


@dataclass
class _GeminiTurn:
    text: str
    tool_calls: list
    model_content: Any


class GeminiBackend:
    """Adapt native Gemini Content to the existing auditor tool loop."""

    def __init__(self, model=GEMINI_DEFAULT_MODEL, *, client=None):
        from google import genai
        from google.genai import types

        self.model = model
        self.types = types
        self.demo_tool = None
        self.trace = {"requests": [], "native_calls": [], "tool_results": []}
        if client is None:
            key = os.environ.get("GEMINI_API_KEY", "").strip()
            if not key:
                raise ValueError("Set GEMINI_API_KEY before using the Gemini provider.")
            client = genai.Client(
                api_key=key,
                vertexai=False,
                http_options=types.HttpOptions(
                    api_version="v1beta",
                    timeout=45000,
                    retry_options=types.HttpRetryOptions(
                        attempts=3,
                        initial_delay=5,
                        max_delay=25,
                        http_status_codes=[429, 500, 502, 503, 504],
                    ),
                ),
            )
        self.client = client

    def complete(self, system, messages, specs):
        types = self.types
        contents = [
            message if isinstance(message, types.Content) else types.Content(
                role="user", parts=[types.Part(text=message["content"])]
            )
            for message in messages
        ]
        tool_result_turn = any(
            part.function_response is not None
            for part in (contents[-1].parts or [])
        )
        declarations = []
        for spec in specs:
            if self.demo_tool and spec["name"] != self.demo_tool:
                continue
            schema = spec.get("parameters") or {}
            declarations.append(types.FunctionDeclaration(
                name=spec["name"],
                description=spec["description"],
                parameters_json_schema=schema if schema.get("properties") else None,
            ))
        mode = "AUTO"
        if self.demo_tool:
            if not declarations:
                raise ValueError(f"Unknown demo tool: {self.demo_tool}")
            mode = "NONE" if tool_result_turn else "ANY"

        request = {
            "phase": "return_tool_results" if tool_result_turn else "request_tool",
            "roles": [content.role for content in contents],
            "mode": mode,
            "response_received": False,
        }
        self.trace["requests"].append(request)
        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system,
                tools=[types.Tool(function_declarations=declarations)],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                tool_config=types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(mode=mode)
                ),
            ),
        )
        request["response_received"] = True
        candidates = response.candidates or []
        if not candidates or candidates[0].content is None:
            raise RuntimeError("Gemini returned no candidate content.")
        candidate = candidates[0]
        request["finish_reason"] = (
            str(candidate.finish_reason) if candidate.finish_reason else None
        )
        model_content = candidate.content
        calls = []
        for part in model_content.parts or []:
            call = part.function_call
            if call is None:
                continue
            if not call.name:
                raise RuntimeError("Gemini returned a function call without a name.")
            arguments = dict(call.args or {})
            calls.append(ToolCall(call.id, call.name, arguments))
            self.trace["native_calls"].append({
                "id": call.id,
                "name": call.name,
                "arguments": arguments,
                "has_thought_signature": bool(part.thought_signature),
            })
        answer = "".join(
            part.text or "" for part in (model_content.parts or []) if not part.thought
        )
        return _GeminiTurn(answer, calls, model_content)

    def assistant_message(self, turn):
        # Replay the SDK response itself. Rebuilding its parts loses signatures.
        return turn.model_content

    def tool_result_messages(self, results):
        parts = []
        for call, payload in results:
            try:
                value = json.loads(payload)
                json.dumps(value, allow_nan=False)
            except ValueError:
                value = payload
            body = value if isinstance(value, dict) and "error" in value else {"output": value}
            parts.append(self.types.Part(
                function_response=self.types.FunctionResponse(
                    id=call.id, name=call.name, response=body
                )
            ))
            self.trace["tool_results"].append({
                "id": call.id, "name": call.name, "response": body,
            })
        return [self.types.Content(role="user", parts=parts)]


def make_backend(provider: str, model: Optional[str], base_url: Optional[str]):
    if provider == "gemini":
        if base_url:
            raise ValueError("--base-url is only supported for OpenAI-compatible providers.")
        return GeminiBackend(model or GEMINI_DEFAULT_MODEL)
    if provider == "anthropic":
        return AnthropicBackend(model or os.environ.get("AUDITOR_MODEL", "claude-sonnet-5-5"))
    if provider == "openai":
        return OpenAIBackend(
            model or os.environ.get("AUDITOR_MODEL", "gpt-4o-mini"), base_url=base_url
        )
    raise ValueError(f"unknown provider {provider}")


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """You are a meticulous ML data auditor for an object-detection dataset (COCO format) and its training run.
Rules:
1. Ground every factual claim either in the RETRIEVED CONTEXT (cite chunk ids in square brackets, e.g. [category::capacitor]) or in a tool result (write "(tool: name)").
2. Never estimate or mentally compute numbers that a tool can compute exactly - call the tool. Retrieved chunks are only a sample of the data.
3. If neither the context nor the tools support a claim, say that you cannot verify it.
4. Be concise and structured: verdict first, then evidence with numbers, then concrete remediation steps."""

MAX_TOOL_CHARS = 6000


@dataclass
class AgentResult:
    question: str
    answer: str
    retrieved: List[Tuple[str, float]]
    tool_calls: List[Dict[str, Any]]


class AuditorAgent:
    def __init__(
        self,
        tools: DatasetTools,
        store: VectorStore,
        embedder: Embedder,
        backend: Any,
        top_k: int = 6,
        max_steps: int = 6,
    ) -> None:
        self.tools, self.store, self.embedder, self.backend = tools, store, embedder, backend
        self.top_k, self.max_steps = top_k, max_steps

    def retrieve(self, question: str) -> List[Tuple[str, str, float]]:
        return self.store.query(self.embedder.embed([question])[0], self.top_k)

    def ask(self, question: str) -> AgentResult:
        hits = self.retrieve(question)
        context = "\n\n".join(f"[{cid}] {doc}" for cid, doc, _ in hits)
        messages: List[dict] = [
            {
                "role": "user",
                "content": f"QUESTION: {question}\n\nRETRIEVED CONTEXT (top-{len(hits)} chunks by cosine similarity):\n{context}",
            }
        ]
        log: List[Dict[str, Any]] = []
        answer = "(tool-step limit reached without a final answer)"
        for _ in range(self.max_steps):
            turn = self.backend.complete(SYSTEM_PROMPT, messages, TOOL_SPECS)
            messages.append(self.backend.assistant_message(turn))
            if not turn.tool_calls:
                answer = turn.text
                break
            results = []
            for call in turn.tool_calls:
                out = execute_tool(self.tools, call.name, call.arguments)
                payload = json.dumps(_py(out), default=str)
                if len(payload) > MAX_TOOL_CHARS:
                    payload = payload[:MAX_TOOL_CHARS] + '..."[truncated]"'
                results.append((call, payload))
                log.append({"tool": call.name, "arguments": call.arguments, "result": payload})
            messages.extend(self.backend.tool_result_messages(results))
        return AgentResult(question, answer, [(cid, dist) for cid, _, dist in hits], log)


def load_auditor(
    ann: Path,
    metrics: Optional[Path],
    store_dir: Path,
    embedder_name: str,
    provider: str,
    model: Optional[str],
    base_url: Optional[str],
    top_k: int = 6,
) -> AuditorAgent:
    coco = json.loads(Path(ann).read_text())
    met = json.loads(Path(metrics).read_text()) if metrics and Path(metrics).exists() else None
    if met is None:
        LOGGER.warning("No metrics file found; training questions will be unanswerable")
    chunks = build_chunks(coco, met)
    embedder: Embedder = (
        HashingEmbedder() if embedder_name == "hash" else SentenceTransformerEmbedder()
    )
    if isinstance(embedder, HashingEmbedder):
        embedder.fit([c.text for c in chunks])
    store = VectorStore(store_dir)
    store.rebuild(chunks, embedder.embed([c.text for c in chunks]))
    LOGGER.info("Ingested %d chunks into %s (embedder=%s)", len(chunks), store_dir, embedder.name)
    return AuditorAgent(
        DatasetTools(coco, met), store, embedder, make_backend(provider, model, base_url), top_k
    )


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
DEMO_QUESTIONS = [
    "Give me a health check of this dataset: size, annotation density and anything that looks off.",
    "Is the dataset class-imbalanced? Quantify it and tell me which classes need more data or loss re-weighting.",
    "Are there suspiciously small bounding boxes? Compute areas and list the worst offenders.",
    "Do the stored COCO area values agree with the segmentation polygons?",
    "Did training overfit? Which epoch should I have stopped at, and is the model still improving?",
]


def run_demo(agent: AuditorAgent, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Auditor demo transcript\n"]
    tools_by_question = []
    for q in DEMO_QUESTIONS:
        res = agent.ask(q)
        tools_by_question.append({call["tool"] for call in res.tool_calls})
        print(f"\n=== Q: {q}")
        print("retrieved:", ", ".join(f"{cid} ({d:.2f})" for cid, d in res.retrieved))
        for t in res.tool_calls:
            print(f"  -> tool {t['tool']}({json.dumps(t['arguments'])})")
        print(res.answer)
        lines += [
            f"## Q: {q}\n",
            "**Retrieved chunks:** "
            + ", ".join(f"`{c}` (d={d:.2f})" for c, d in res.retrieved)
            + "\n",
        ]
        for t in res.tool_calls:
            lines.append(
                f"- **tool call** `{t['tool']}({json.dumps(t['arguments'])})` -> `{t['result'][:400]}`"
            )
        lines += ["", res.answer, ""]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nTranscript written to {out_path}")
    answered_with_tools = [names for names in tools_by_question if names]
    if len(answered_with_tools) < 2 or len(set().union(*answered_with_tools)) < 2:
        raise SystemExit("Demo did not observe two different tools across distinct questions.")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("command", choices=["demo", "ask", "chat", "tools"])
    p.add_argument("question", nargs="?")
    p.add_argument("--ann", default="data/annotations.json")
    p.add_argument("--metrics", default="runs/boardnet/metrics.json")
    p.add_argument("--store", default="runs/vector_store")
    p.add_argument("--embedder", choices=["st", "hash"], default="st")
    p.add_argument("--provider", choices=["anthropic", "openai", "gemini"], default="anthropic")
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--out", default="outputs/audit_demo.md")
    args = p.parse_args()

    if args.command == "tools":  # LLM-free: run every tool and print the raw JSON
        coco = json.loads(Path(args.ann).read_text())
        met = json.loads(Path(args.metrics).read_text()) if Path(args.metrics).exists() else None
        tools = DatasetTools(coco, met)
        for spec in TOOL_SPECS:
            print(
                f"\n### {spec['name']}\n{json.dumps(_py(execute_tool(tools, spec['name'], {})), indent=2)[:2500]}"
            )
        return

    agent = load_auditor(
        Path(args.ann),
        Path(args.metrics),
        Path(args.store),
        args.embedder,
        args.provider,
        args.model,
        args.base_url,
        args.top_k,
    )
    if args.command == "demo":
        run_demo(agent, Path(args.out))
    elif args.command == "ask":
        if not args.question:
            p.error("ask requires a question")
        res = agent.ask(args.question)
        print(res.answer)
    else:
        print("Dataset auditor ready. Empty line to quit.")
        while q := input("\nask> ").strip():
            res = agent.ask(q)
            print("tools used:", [t["tool"] for t in res.tool_calls] or "none")
            print(res.answer)


if __name__ == "__main__":
    main()
