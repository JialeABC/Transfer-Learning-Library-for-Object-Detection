"""OSSA COCO dataset adapter for faster-rcnn.pytorch."""
import json
import os
from pathlib import Path
from collections import defaultdict

import numpy as np
import scipy.sparse
from .imdb import imdb

DATASET_ROOT = Path(r"D:\Deeplearning_code\yolov8\OSSA\dataset")


class ossa(imdb):
    def __init__(self, split, root=None):
        if split not in ("rgb_train", "ir_train", "ir_val"):
            raise ValueError("Unknown OSSA split: " + split)
        super().__init__("ossa_" + split, ("__background__", "vehicle"))
        self._image_set = split
        self._root = Path(root or os.environ.get("OSSA_DATASET_ROOT", str(DATASET_ROOT)))
        self._data_path = self._root / split
        self._ann_file = self._root / "annotations" / (split + ".json")
        self._roidb_handler = self.gt_roidb
        self._class_to_ind = dict(zip(self.classes, range(self.num_classes)))
        self.config = {"cleanup": True, "use_salt": False, "use_diff": False,
                       "matlab_eval": False, "rpn_file": None, "min_size": 2}
        if not self._data_path.is_dir():
            raise FileNotFoundError(str(self._data_path))
        with self._ann_file.open(encoding="utf-8-sig") as f:
            data = json.load(f)
        self._images = {im["id"]: im for im in data["images"]}
        self._image_index = [im["id"] for im in data["images"]]
        if len(self._images) != len(self._image_index):
            raise ValueError("Duplicate image IDs")
        self._annotations = defaultdict(list)
        cats = data.get("categories", [])
        if split != "ir_train":
            if len(cats) != 1:
                raise ValueError("Expected one vehicle category; got " + str(cats))
            self._category_id = cats[0]["id"]
            for ann in data["annotations"]:
                if ann["category_id"] != self._category_id:
                    raise ValueError("Unexpected category ID")
                if ann["image_id"] not in self._images:
                    raise ValueError("Unknown annotation image ID")
                self._annotations[ann["image_id"]].append(ann)
        # Target training annotations are deliberately not loaded into roidb.

    def image_path_from_index(self, index):
        name = self._images[index]["file_name"]
        path = self._data_path / name
        if not path.is_file():
            path = self._root / name
        if not path.is_file():
            raise FileNotFoundError(str(path))
        return str(path.resolve())

    def image_path_at(self, i):
        return self.image_path_from_index(self._image_index[i])

    def image_id_at(self, i):
        return self._image_index[i]

    def default_roidb(self):
        return self.gt_roidb()

    def gt_roidb(self):
        return [self._load_annotation(i) for i in self._image_index]

    def _load_annotation(self, index):
        im = self._images[index]
        width, height = int(im["width"]), int(im["height"])
        boxes = []
        for ann in self._annotations.get(index, []):
            if ann.get("iscrowd", 0):
                continue
            x, y, w, h = map(float, ann["bbox"])
            if not np.isfinite([x, y, w, h]).all() or w <= 0 or h <= 0:
                continue
            x1, y1 = max(0., x), max(0., y)
            x2, y2 = min(width - 1., x + w - 1.), min(height - 1., y + h - 1.)
            if x2 < x1 or y2 < y1:
                continue
            boxes.append([x1, y1, x2, y2])
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        n = len(boxes)
        overlaps = np.zeros((n, self.num_classes), dtype=np.float32)
        overlaps[:, 1] = 1.
        return {
            "boxes": boxes,
            "gt_classes": np.ones(n, dtype=np.int32),
            "gt_ishard": np.zeros(n, dtype=np.int32),
            "gt_overlaps": scipy.sparse.csr_matrix(overlaps),
            "flipped": False,
            "seg_areas": ((boxes[:, 2]-boxes[:, 0]+1) *
                          (boxes[:, 3]-boxes[:, 1]+1)).astype(np.float32),
            "width": width, "height": height,
        }

    def append_flipped_images(self):
        n = self.num_images
        for i in range(n):
            entry = self.roidb[i].copy()
            boxes = entry["boxes"].copy()
            width = self._images[self._image_index[i]]["width"]
            boxes[:, 0] = width - entry["boxes"][:, 2] - 1
            boxes[:, 2] = width - entry["boxes"][:, 0] - 1
            entry.update(boxes=boxes, flipped=True)
            self.roidb.append(entry)
        self._image_index = self._image_index * 2

    def evaluate_detections(self, all_boxes, output_dir=None):
        if self._image_set != "ir_val":
            raise ValueError("Evaluation is supported on ir_val only")
        output_dir = Path(output_dir or "output")
        output_dir.mkdir(parents=True, exist_ok=True)
        predictions = []
        for i, image_id in enumerate(self._image_index):
            dets = np.asarray(all_boxes[1][i]).reshape(-1, 5)
            for x1, y1, x2, y2, score in dets:
                predictions.append({"image_id": image_id,
                    "category_id": self._category_id,
                    "bbox": [float(x1), float(y1), float(x2-x1+1), float(y2-y1+1)],
                    "score": float(score)})
        path = output_dir / "predictions.json"
        path.write_text(json.dumps(predictions), encoding="utf-8")
        print("Predictions saved:", path)
        print("Use the shared OSSA evaluator for final metrics.")
