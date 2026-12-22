import torch.nn.functional as F
class RoICropFunction:
    def __call__(self, features, grid_yx):
        n = grid_yx.shape[0]
        if n % features.shape[0]:
            raise ValueError("Unequal ROI counts per image")
        return F.grid_sample(features.repeat_interleave(n // features.shape[0], dim=0),
                             grid_yx.flip(-1), align_corners=True)
