"""Regression checks and a synthetic CPU smoke run."""

import json

import cv2
import numpy as np
import torch

from collect_and_annotate import validate_coco
from dataset import mask_to_box, transform_boxes, transform_sample, translation
from train import TrainConfig, run_training


def test_affine_moves_pixels_boxes_and_masks_together():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[8:16, 4:11] = 255
    boxes = np.array([[4, 8, 11, 16]], dtype=np.float32)
    polygon = np.array([[4, 8], [11, 8], [11, 16], [4, 16]])
    matrix = translation(3, -2)
    sample = transform_sample(image, boxes, np.array([0]), [[polygon]], 32, matrix,
                              with_masks=True)
    np.testing.assert_allclose(transform_boxes(matrix, boxes), [[7, 6, 14, 14]])
    np.testing.assert_array_equal(sample.boxes[0], mask_to_box(sample.masks[0]))
    assert sample.image[8, 9, 0] == 255
    assert sample.masks[0, 8, 9] == 1
    assert sample.masks[0, 16, 5] == 0


def test_synthetic_training_smoke(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "rectangle"}]}
    for idx in range(1, 9):
        name = f"{idx}.png"
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        image[20:40, idx + 8:idx + 32] = 255
        assert cv2.imwrite(str(images / name), image)
        coco["images"].append({"id": idx, "file_name": name, "width": 64, "height": 64})
        coco["annotations"].append({
            "id": idx, "image_id": idx, "category_id": 1, "bbox": [idx + 8, 20, 24, 20],
            "area": 480, "iscrowd": 0, "segmentation": [],
        })
    annotations = tmp_path / "synthetic.json"
    annotations.write_text(json.dumps(coco), encoding="utf-8")
    assert validate_coco(annotations, images, check_files=True) == []
    torch.set_num_threads(1)
    summary = run_training(TrainConfig(
        ann=str(annotations), img_dir=str(images), out=str(tmp_path), name="synthetic_smoke",
        device="cpu", epochs=1, warmup_epochs=0, workers=0, img_size=64, batch_size=2,
        width=8,
    ))
    run_dir = tmp_path / "synthetic_smoke"
    assert summary["epochs_run"] == 1
    assert (run_dir / "best.pt").is_file()
    assert (run_dir / "split.json").is_file()
    assert list((run_dir / "tb").glob("events.*"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert np.isfinite(metrics["history"][0]["val_loss"])
