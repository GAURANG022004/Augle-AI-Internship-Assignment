"""Phase 1: Playwright scraping, zero-shot auto-labelling and COCO export.

Sub-commands
------------
``scrape``    download >=150 high-resolution circuit-board photos from
              Wikimedia Commons with Playwright (licensed, scraper-friendly).
``annotate``  run Grounding DINO (boxes) + SAM (masks) and write COCO JSON.
``validate``  strict COCO schema / geometry validation (run before Phase 2).
``all``       scrape -> annotate -> validate.

Heavy libraries (playwright, torch, transformers) are imported lazily so the
validator can be imported from anywhere without them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote, unquote

import cv2
import numpy as np

LOGGER = logging.getLogger("collect_and_annotate")

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
CC_LICENSE = re.compile(
    r"https?://creativecommons\.org/(?:licenses/by(?:-sa)?/\d\.\d"
    r"(?:/[a-z-]+)?|publicdomain/(?:zero|mark)/1\.0)/?"
)
SEARCH_URL = (
    "https://commons.wikimedia.org/w/index.php?search={q}&title=Special:Search"
    "&profile=advanced&fulltext=1&ns6=1&limit=100&offset={offset}"
)
FILEPATH_URL = "https://commons.wikimedia.org/wiki/Special:FilePath/{name}"
RESULT_SELECTOR = "ul.mw-search-results li.mw-search-result .mw-search-result-heading a"
DEFAULT_QUERIES = [
    "printed circuit board",
    "circuit board",
    "motherboard",
    "electronic circuit board",
    "PCB components",
    "integrated circuit board macro",
    "electronic components board",
]
DEFAULT_CLASSES = ["circuit board", "microchip", "capacitor", "connector"]


# --------------------------------------------------------------------------- #
# Step 1: Playwright scraping
# --------------------------------------------------------------------------- #
def dhash(image: np.ndarray, size: int = 8) -> int:
    """64-bit difference hash used to drop near-duplicate downloads."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def scrape_images(
    queries: Sequence[str],
    out_dir: Path,
    target: int = 170,
    min_short: int = 600,
    min_long: int = 1000,
    width: int = 1600,
    delay: float = 0.4,
    headless: bool = True,
) -> List[dict]:
    """Collect images through a real browser session; returns the provenance manifest."""
    from playwright.sync_api import sync_playwright

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir.parent / "scrape_manifest.json"
    manifest: List[dict] = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    seen_names = {m["title"] for m in manifest}
    hashes = []
    for m in manifest:
        img = cv2.imread(str(out_dir / m["file_name"]))
        if img is None or not m.get("license_url"):
            raise ValueError(f"Invalid manifest entry for {m['file_name']}. Collect into a fresh directory.")
        h, w = img.shape[:2]
        if min(h, w) < min_short or max(h, w) < min_long:
            raise ValueError(f"{m['file_name']} is below the requested resolution.")
        digest = dhash(img)
        if any(hamming(digest, other) <= 4 for other in hashes):
            raise ValueError(f"Duplicate manifest image {m['file_name']}.")
        hashes.append(digest)

    if len(manifest) >= target:
        return manifest
    contact = os.environ.get("AUGLE_COLLECTOR_CONTACT", "").strip()
    if not contact:
        raise ValueError("Set AUGLE_COLLECTOR_CONTACT to a valid email or contact page.")

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=headless)
        context = browser.new_context(user_agent=f"AugleDatasetCollector/1.0 ({contact})")
        page = context.new_page()
        try:
            for query in queries:
                for offset in range(0, 500, 100):
                    if len(manifest) >= target:
                        break
                    page.goto(
                        SEARCH_URL.format(q=quote(query), offset=offset),
                        wait_until="domcontentloaded",
                    )
                    hrefs = page.eval_on_selector_all(
                        RESULT_SELECTOR, "els => els.map(e => e.getAttribute('href'))"
                    )
                    if not hrefs:
                        break
                    LOGGER.info("query=%r offset=%d -> %d result pages", query, offset, len(hrefs))
                    for href in hrefs:
                        if len(manifest) >= target:
                            break
                        if not href or "/wiki/File:" not in href:
                            continue
                        title = unquote(href.split("/wiki/File:", 1)[1])
                        if title in seen_names or not title.lower().endswith(
                            (".jpg", ".jpeg", ".png")
                        ):
                            continue
                        seen_names.add(title)
                        entry = _download_one(
                            context,
                            title,
                            out_dir,
                            len(manifest),
                            width,
                            min_short,
                            min_long,
                            hashes,
                        )
                        if entry:
                            manifest.append(entry)
                            temporary = manifest_path.with_suffix(".tmp")
                            temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                            temporary.replace(manifest_path)
                            LOGGER.info("[%03d/%d] %s", len(manifest), target, title)
                        time.sleep(delay)
        finally:
            browser.close()
    LOGGER.info("Scraped %d images into %s", len(manifest), out_dir)
    return manifest


def _commons_license(context, title: str) -> Optional[dict]:
    """Return Commons attribution metadata for the Creative Commons licenses we accept."""
    response = context.request.get(
        COMMONS_API,
        params={
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "prop": "imageinfo",
            "iiprop": "extmetadata",
            "iiextmetadatafilter": "Artist|Credit|Attribution|LicenseShortName|LicenseUrl|NonFree",
            "titles": f"File:{title}",
        },
        timeout=60_000,
    )
    try:
        if not response.ok:
            return None
        pages = response.json().get("query", {}).get("pages", [])
        if not pages or not pages[0].get("imageinfo"):
            return None
        metadata = pages[0]["imageinfo"][0].get("extmetadata", {})
        fields = {
            "artist": "Artist",
            "credit": "Credit",
            "attribution": "Attribution",
            "license": "LicenseShortName",
            "license_url": "LicenseUrl",
        }
        result = {key: metadata.get(field, {}).get("value", "") for key, field in fields.items()}
        if metadata.get("NonFree", {}).get("value", "").lower() in {"1", "true"}:
            return None
        if not CC_LICENSE.fullmatch(result["license_url"]):
            return None
        if not result["attribution"] and not result["artist"]:
            return None
        return result
    finally:
        response.dispose()


def _download_one(
    context,
    title: str,
    out_dir: Path,
    idx: int,
    width: int,
    min_short: int,
    min_long: int,
    hashes: List[int],
) -> Optional[dict]:
    for url in (
        FILEPATH_URL.format(name=quote(title)) + f"?width={width}",
        FILEPATH_URL.format(name=quote(title)),
    ):
        try:
            resp = context.request.get(url, timeout=60_000)
        except Exception as exc:  # network hiccup: try next URL / next image
            LOGGER.debug("request failed for %s: %s", title, exc)
            continue
        if resp.ok:
            break
        resp.dispose()
    else:
        return None
    try:
        data = resp.body()
        source_url = resp.url
    finally:
        resp.dispose()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    if min(h, w) < min_short or max(h, w) < min_long:
        return None
    digest = dhash(img)
    if any(hamming(digest, other) <= 4 for other in hashes):
        return None
    metadata = _commons_license(context, title)
    if metadata is None:
        return None
    file_name = f"img_{idx:04d}.jpg"
    destination = out_dir / file_name
    if not cv2.imwrite(str(destination), img, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"Could not save {destination}")
    hashes.append(digest)
    return {
        **metadata,
        "file_name": file_name,
        "title": title,
        "width": w,
        "height": h,
        "sha1": hashlib.sha1(data).hexdigest(),
        "saved_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "download_url": source_url,
        "source_page": "https://commons.wikimedia.org/wiki/File:" + quote(title),
    }


# --------------------------------------------------------------------------- #
# Step 2: zero-shot annotation (Grounding DINO boxes -> SAM masks)
# --------------------------------------------------------------------------- #
@dataclass
class Detection:
    label: int
    score: float
    box: np.ndarray  # xyxy, continuous pixel coordinates
    polygons: List[np.ndarray]  # each (n, 2)
    mask_area: float


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> List[int]:
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while len(order):
        i = order[0]
        keep.append(int(i))
        if len(order) == 1:
            break
        rest = order[1:]
        ix1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        iy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        ix2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        iy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def mask_to_polygons(
    mask: np.ndarray, min_area: float = 12.0, eps_frac: float = 0.002
) -> List[np.ndarray]:
    """Binary mask -> simplified external polygons in continuous coordinates."""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polys = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        approx = cv2.approxPolyDP(cnt, eps_frac * cv2.arcLength(cnt, True), True).reshape(-1, 2)
        if len(approx) >= 3:
            polys.append(
                approx.astype(np.float64) + 0.5
            )  # pixel index -> pixel-centre in continuous space
    return polys


class ZeroShotAnnotator:
    """Grounding DINO for open-vocabulary boxes, SAM for per-box masks."""

    def __init__(
        self,
        classes: Sequence[str],
        dino_id: str = "IDEA-Research/grounding-dino-tiny",
        sam_id: str = "facebook/sam-vit-base",
        device: str = "auto",
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
        nms_iou: float = 0.5,
        use_sam: bool = True,
        max_dets: int = 60,
        min_side_px: float = 8.0,
        max_area_frac: float = 0.98,
    ) -> None:
        import torch
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            SamModel,
            SamProcessor,
        )

        self.torch = torch
        self.device = torch.device(
            "cuda"
            if device == "auto" and torch.cuda.is_available()
            else ("cpu" if device == "auto" else device)
        )
        self.classes = [c.lower() for c in classes]
        self.prompt = " ".join(c + "." for c in self.classes)
        self.box_thr, self.text_thr, self.nms_iou = box_threshold, text_threshold, nms_iou
        self.max_dets, self.min_side, self.max_area_frac = max_dets, min_side_px, max_area_frac
        self.dino_proc = AutoProcessor.from_pretrained(dino_id)
        self.dino = (
            AutoModelForZeroShotObjectDetection.from_pretrained(dino_id).to(self.device).eval()
        )
        self.use_sam = use_sam
        if use_sam:
            self.sam_proc = SamProcessor.from_pretrained(sam_id)
            self.sam = SamModel.from_pretrained(sam_id).to(self.device).eval()

    def _match_class(self, phrase: str) -> Optional[int]:
        """Map a (possibly merged) DINO phrase back to exactly one prompt class."""
        hits = [i for i, c in enumerate(self.classes) if c in phrase.lower()]
        return hits[0] if len(hits) == 1 else None

    def _detect_boxes(self, pil_image) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        torch = self.torch
        inputs = self.dino_proc(images=pil_image, text=self.prompt, return_tensors="pt").to(
            self.device
        )
        with torch.no_grad():
            outputs = self.dino(**inputs)
        kwargs = dict(
            input_ids=inputs.input_ids,
            text_threshold=self.text_thr,
            target_sizes=[pil_image.size[::-1]],
        )
        try:  # transformers >= 4.51 renamed box_threshold -> threshold
            res = self.dino_proc.post_process_grounded_object_detection(
                outputs, threshold=self.box_thr, **kwargs
            )[0]
        except TypeError:
            res = self.dino_proc.post_process_grounded_object_detection(
                outputs, box_threshold=self.box_thr, **kwargs
            )[0]
        phrases = res.get("text_labels", res.get("labels"))
        boxes, scores = res["boxes"].cpu().numpy(), res["scores"].cpu().numpy()
        labels = [self._match_class(str(p)) for p in phrases]
        keep = [i for i, l in enumerate(labels) if l is not None]
        return boxes[keep], scores[keep], [labels[i] for i in keep]

    def annotate(self, image_bgr: np.ndarray) -> List[Detection]:
        from PIL import Image

        h, w = image_bgr.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        boxes, scores, labels = self._detect_boxes(pil)
        if len(boxes) == 0:
            return []
        boxes = np.clip(boxes, 0, [w, h, w, h]).astype(np.float64)
        labels_arr = np.array(labels)
        kept: List[int] = []
        for c in np.unique(labels_arr):  # class-wise NMS
            idx = np.where(labels_arr == c)[0]
            kept += [int(idx[i]) for i in nms_xyxy(boxes[idx], scores[idx], self.nms_iou)]
        good = []
        for i in sorted(kept, key=lambda j: -scores[j])[: self.max_dets]:
            bw, bh = boxes[i, 2] - boxes[i, 0], boxes[i, 3] - boxes[i, 1]
            if bw < self.min_side or bh < self.min_side or bw * bh > self.max_area_frac * w * h:
                continue
            good.append(i)
        if not good:
            return []

        masks = self._segment(pil, boxes[good]) if self.use_sam else [None] * len(good)
        dets: List[Detection] = []
        for i, mask in zip(good, masks):
            if mask is None:
                dets.append(
                    Detection(
                        labels[i],
                        float(scores[i]),
                        boxes[i],
                        [],
                        float((boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])),
                    )
                )
                continue
            polys = mask_to_polygons(mask)
            if not polys:
                continue
            pts = np.concatenate(polys)
            box = np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()])
            dets.append(Detection(labels[i], float(scores[i]), box, polys, float(mask.sum())))
        return dets

    def _segment(self, pil_image, boxes: np.ndarray) -> List[np.ndarray]:
        torch = self.torch
        inputs = self.sam_proc(pil_image, input_boxes=[boxes.tolist()], return_tensors="pt").to(
            self.device
        )
        with torch.no_grad():
            outputs = self.sam(**inputs, multimask_output=False)
        masks = self.sam_proc.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )[0]
        return [m[0].numpy().astype(np.uint8) for m in masks]


# --------------------------------------------------------------------------- #
# Step 3: COCO assembly + strict validation
# --------------------------------------------------------------------------- #
def build_coco(
    image_dir: Path,
    annotator: ZeroShotAnnotator,
    classes: Sequence[str],
    preview_dir: Optional[Path] = None,
    preview_n: int = 12,
) -> dict:
    files = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    manifest_path = image_dir.parent / "scrape_manifest.json"
    provenance = {}
    if manifest_path.exists():
        provenance = {
            row["file_name"]: row
            for row in json.loads(manifest_path.read_text(encoding="utf-8"))
        }
        files = [image_dir / name for name in sorted(provenance)]
    licenses = {}
    coco = {
        "info": {
            "description": "Auto-labelled circuit-board dataset (Grounding DINO + SAM)",
            "version": "1.0",
            "date_created": datetime.now(timezone.utc).isoformat(),
            "contributor": "Augle AI intern assignment",
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": i + 1, "name": c, "supercategory": "electronics"} for i, c in enumerate(classes)
        ],
    }
    ann_id = 1
    for img_id, path in enumerate(files, start=1):
        image = cv2.imread(str(path))
        if image is None:
            LOGGER.warning("Unreadable image skipped: %s", path)
            continue
        h, w = image.shape[:2]
        record = {"id": img_id, "file_name": path.name, "width": w, "height": h}
        source = provenance.get(path.name)
        if source is not None:
            url = source["license_url"]
            if url not in licenses:
                licenses[url] = len(licenses) + 1
                coco["licenses"].append(
                    {"id": licenses[url], "name": source["license"], "url": url}
                )
            record.update(license=licenses[url], coco_url=source["source_page"])
        coco["images"].append(record)
        dets = annotator.annotate(image)
        for d in dets:
            x1, y1, x2, y2 = (float(v) for v in d.box)
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": d.label + 1,
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                    "area": round(d.mask_area, 2),
                    "iscrowd": 0,
                    "score": round(d.score, 4),
                    "segmentation": [np.round(p.reshape(-1), 2).tolist() for p in d.polygons],
                }
            )
            ann_id += 1
        LOGGER.info("[%03d/%d] %s -> %d objects", img_id, len(files), path.name, len(dets))
        if preview_dir and img_id <= preview_n:
            preview_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(preview_dir / path.name),
                _draw_preview(image, coco["annotations"][-len(dets) :] if dets else [], classes),
            )
    return coco


def _draw_preview(image: np.ndarray, anns: Sequence[dict], classes: Sequence[str]) -> np.ndarray:
    out = image.copy()
    rng = np.random.default_rng(0)
    colors = rng.integers(60, 255, size=(len(classes), 3))
    for a in anns:
        color = tuple(int(c) for c in colors[a["category_id"] - 1])
        x, y, w, h = (int(v) for v in a["bbox"])
        for seg in a["segmentation"]:
            cv2.polylines(
                out, [np.round(np.array(seg).reshape(-1, 2)).astype(np.int32)], True, color, 2
            )
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            out,
            classes[a["category_id"] - 1],
            (x, max(y - 4, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )
    return out


class CocoValidationError(ValueError):
    pass


def validate_coco(
    path: Path | str,
    image_dir: Optional[Path | str] = None,
    check_files: bool = False,
    raise_on_error: bool = True,
    tol: float = 1.0,
) -> List[str]:
    """Validate COCO structure, referential integrity and geometry. Returns the list of errors."""
    errors: List[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    for key in ("images", "annotations", "categories"):
        if not isinstance(data.get(key), list):
            errors.append(f"missing or non-list top-level key '{key}'")
    if errors:
        return _finish(errors, raise_on_error)

    img_by_id: Dict[int, dict] = {}
    for im in data["images"]:
        miss = {"id", "file_name", "width", "height"} - im.keys()
        if miss:
            errors.append(f"image {im.get('id')} missing {sorted(miss)}")
            continue
        if im["id"] in img_by_id:
            errors.append(f"duplicate image id {im['id']}")
        if im["width"] <= 0 or im["height"] <= 0:
            errors.append(f"image {im['id']} has non-positive size")
        img_by_id[im["id"]] = im
        if check_files and image_dir is not None:
            image = cv2.imread(str(Path(image_dir) / im["file_name"]))
            if image is None:
                errors.append(f"image file missing or unreadable: {im['file_name']}")
            elif image.shape[:2] != (im["height"], im["width"]):
                errors.append(f"image {im['id']} dimensions differ from COCO metadata")

    cat_ids = set()
    for c in data["categories"]:
        if {"id", "name"} - c.keys():
            errors.append(f"category malformed: {c}")
            continue
        if c["id"] in cat_ids:
            errors.append(f"duplicate category id {c['id']}")
        cat_ids.add(c["id"])

    ann_ids = set()
    for a in data["annotations"]:
        miss = {"id", "image_id", "category_id", "bbox", "area", "iscrowd"} - a.keys()
        if miss:
            errors.append(f"annotation {a.get('id')} missing {sorted(miss)}")
            continue
        aid = a["id"]
        if aid in ann_ids:
            errors.append(f"duplicate annotation id {aid}")
        ann_ids.add(aid)
        if a["image_id"] not in img_by_id:
            errors.append(f"annotation {aid}: unknown image_id {a['image_id']}")
            continue
        if a["category_id"] not in cat_ids:
            errors.append(f"annotation {aid}: unknown category_id {a['category_id']}")
        bbox = a["bbox"]
        if not isinstance(bbox, list) or len(bbox) != 4 or not all(
            type(v) in (int, float) and math.isfinite(v) for v in bbox
        ):
            errors.append(f"annotation {aid}: bbox must be 4 numbers [x,y,w,h]")
            continue
        x, y, w, h = bbox
        im = img_by_id[a["image_id"]]
        if w <= 0 or h <= 0:
            errors.append(f"annotation {aid}: non-positive bbox size {bbox}")
        if x < -tol or y < -tol or x + w > im["width"] + tol or y + h > im["height"] + tol:
            errors.append(
                f"annotation {aid}: bbox {bbox} outside image {im['width']}x{im['height']}"
            )
        area = a["area"]
        if type(area) not in (int, float) or not math.isfinite(area) or area <= 0:
            errors.append(f"annotation {aid}: area must be a finite positive number")
        seg = a.get("segmentation")
        if isinstance(seg, list):
            for poly in seg:
                if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 or not all(
                    type(v) in (int, float) and math.isfinite(v) for v in poly
                ):
                    errors.append(
                        f"annotation {aid}: polygon needs an even number (>=6) of coordinates"
                    )
                    break
        elif seg is not None and not isinstance(seg, dict):
            errors.append(f"annotation {aid}: unsupported segmentation type")

    if not errors:
        try:  # optional second opinion from the reference implementation
            from pycocotools.coco import COCO

            COCO(str(path))
        except ImportError:
            pass
        except Exception as exc:  # pragma: no cover
            errors.append(f"pycocotools failed to load file: {exc}")
    return _finish(errors, raise_on_error)


def _finish(errors: List[str], raise_on_error: bool) -> List[str]:
    if errors and raise_on_error:
        raise CocoValidationError("\n".join(errors[:25]))
    return errors


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _cmd_scrape(args) -> None:
    manifest = scrape_images(
        args.queries,
        Path(args.image_dir),
        args.target,
        args.min_short,
        args.min_long,
        headless=not args.headed,
    )
    if len(manifest) < args.target:
        raise SystemExit(f"Collected {len(manifest)} images, below requested target {args.target}.")


def _cmd_annotate(args) -> None:
    classes = args.classes
    annotator = ZeroShotAnnotator(
        classes,
        args.dino,
        args.sam,
        args.device,
        args.box_threshold,
        args.text_threshold,
        use_sam=not args.no_sam,
    )
    coco = build_coco(
        Path(args.image_dir),
        annotator,
        classes,
        Path(args.preview_dir) if args.preview_dir else None,
    )
    Path(args.ann).parent.mkdir(parents=True, exist_ok=True)
    Path(args.ann).write_text(json.dumps(coco))
    LOGGER.info(
        "Wrote %s: %d images, %d annotations",
        args.ann,
        len(coco["images"]),
        len(coco["annotations"]),
    )
    _cmd_validate(args)


def _cmd_validate(args) -> None:
    errors = validate_coco(args.ann, args.image_dir, check_files=True, raise_on_error=False)
    if errors:
        LOGGER.error(
            "COCO validation FAILED (%d problems):\n  %s", len(errors), "\n  ".join(errors[:25])
        )
        sys.exit(1)
    LOGGER.info("COCO validation passed for %s", args.ann)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("scrape", "annotate", "validate", "all"):
        s = sub.add_parser(name)
        s.add_argument("--image-dir", default="data/images")
        s.add_argument("--ann", default="data/annotations.json")
        s.add_argument("--queries", nargs="+", default=DEFAULT_QUERIES)
        s.add_argument(
            "--target", type=int, default=170, help="images to download (>=150 required)"
        )
        s.add_argument("--min-short", type=int, default=600)
        s.add_argument("--min-long", type=int, default=1000)
        s.add_argument("--headed", action="store_true", help="show the browser window")
        s.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
        s.add_argument("--dino", default="IDEA-Research/grounding-dino-tiny")
        s.add_argument("--sam", default="facebook/sam-vit-base")
        s.add_argument("--device", default="auto")
        s.add_argument("--box-threshold", type=float, default=0.30)
        s.add_argument("--text-threshold", type=float, default=0.25)
        s.add_argument("--no-sam", action="store_true", help="boxes only (faster)")
        s.add_argument("--preview-dir", default="data/preview")
    return p


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    if args.cmd in ("scrape", "all"):
        _cmd_scrape(args)
    if args.cmd in ("annotate", "all"):
        _cmd_annotate(args)
    elif args.cmd == "validate":
        _cmd_validate(args)


if __name__ == "__main__":
    main()
