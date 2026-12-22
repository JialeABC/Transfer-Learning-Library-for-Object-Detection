import torch
from torchvision.ops import nms as tv_nms

def nms(dets, thresh, force_cpu=False):
    boxes = dets[:, :4].clone()
    boxes[:, 2:] += 1  # legacy inclusive xyxy
    scores = dets[:, 4]
    if force_cpu:
        return tv_nms(boxes.cpu(), scores.cpu(), thresh).to(dets.device)
    return tv_nms(boxes, scores, thresh)
