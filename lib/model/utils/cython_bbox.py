# NumPy compatibility implementation of the original Fast R-CNN bbox.pyx.
# Original: Copyright (c) 2015 Microsoft, MIT License.
import numpy as np

DTYPE = np.float64


def _compute(boxes, query_boxes, intersections=False):
    boxes = np.asarray(boxes, dtype=DTYPE)
    query_boxes = np.asarray(query_boxes, dtype=DTYPE)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("boxes must have shape (N, 4)")
    if query_boxes.ndim != 2 or query_boxes.shape[1] != 4:
        raise ValueError("query_boxes must have shape (K, 4)")
    result = np.zeros((len(boxes), len(query_boxes)), dtype=DTYPE)
    area = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
    for k, q in enumerate(query_boxes):
        iw = np.minimum(boxes[:, 2], q[2]) - np.maximum(boxes[:, 0], q[0]) + 1
        ih = np.minimum(boxes[:, 3], q[3]) - np.maximum(boxes[:, 1], q[1]) + 1
        valid = (iw > 0) & (ih > 0)
        inter = iw[valid] * ih[valid]
        qarea = (q[2] - q[0] + 1) * (q[3] - q[1] + 1)
        denominator = qarea if intersections else area[valid] + qarea - inter
        result[valid, k] = inter / denominator
    return result


def bbox_overlaps(boxes, query_boxes):
    return _compute(boxes, query_boxes)


def bbox_intersections(boxes, query_boxes):
    return _compute(boxes, query_boxes, intersections=True)
