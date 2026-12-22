import torch
class RoIAlignFunction:
    def __init__(self, aligned_height, aligned_width, spatial_scale):
        self.h, self.w, self.scale = aligned_height, aligned_width, spatial_scale
    def __call__(self, features, rois):
        _, c, h, w = features.shape
        if h < 2 or w < 2:
            raise ValueError("Legacy RoIAlign requires feature dimensions >= 2")
        outputs = []
        for chunk in rois.detach().split(32):
            b = chunk[:, 0].long()
            x1,y1,x2,y2 = (chunk[:, 1:] * self.scale).unbind(1)
            ys = y1[:,None] + (y2-y1+1).clamp_min(0)[:,None]*torch.linspace(0,1,self.h,device=features.device)
            xs = x1[:,None] + (x2-x1+1).clamp_min(0)[:,None]*torch.linspace(0,1,self.w,device=features.device)
            iy = ys.floor().long().clamp(0,h-2)
            ix = xs.floor().long().clamp(0,w-2)
            dy = (ys-iy)[:, :, None, None]
            dx = (xs-ix)[:, None, :, None]
            def gather(oy,ox):
                return features.permute(0,2,3,1)[b[:,None,None],iy[:,:,None]+oy,ix[:,None,:]+ox]
            out = gather(0,0)*(1-dy)*(1-dx)+gather(1,0)*dy*(1-dx)+gather(0,1)*(1-dy)*dx+gather(1,1)*dy*dx
            valid = ((ys>=0)&(ys<h))[:,:,None] & ((xs>=0)&(xs<w))[:,None,:]
            outputs.append((out*valid[...,None]).permute(0,3,1,2))
        return torch.cat(outputs,0).contiguous() if outputs else features.new_empty((0,c,self.h,self.w))
