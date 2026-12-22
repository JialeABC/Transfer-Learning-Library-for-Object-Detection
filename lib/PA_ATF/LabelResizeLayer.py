import torch
from torch import nn
class ImageLabelResizeLayer(nn.Module):
    def forward(self,x,need_backprop):
        return need_backprop.to(x).reshape(-1,1,1,1).expand(x.shape[0],1,x.shape[2],x.shape[3])
class InstanceLabelResizeLayer(nn.Module):
    def forward(self,x,need_backprop):
        return need_backprop.to(x).reshape(-1,1).repeat_interleave(x.shape[0]//need_backprop.numel(),dim=0).expand_as(x)
class ImageFBlabelResizer(nn.Module):
    def forward(self,x,need_backprop,anchor_label):
        return anchor_label.long()
