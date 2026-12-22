from torchvision.ops import roi_pool
class RoIPoolFunction:
    def __init__(self, pooled_height, pooled_width, spatial_scale):
        self.size = (pooled_height, pooled_width)
        self.scale = spatial_scale
    def __call__(self, features, rois):
        return roi_pool(features, rois, self.size, self.scale)
