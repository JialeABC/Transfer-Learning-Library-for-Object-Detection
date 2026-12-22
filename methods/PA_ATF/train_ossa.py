import _init_paths
import argparse, random, time
from pathlib import Path
import numpy as np
import torch
from model.utils.config import cfg, cfg_from_file
from roi_data_layer.roidb import combined_roidb
from PA_ATF.roibatchLoader import roibatchLoader
from PA_ATF.vgg16 import vgg16

def configure():
    cfg_from_file(str(Path(cfg.ROOT_DIR)/"cfgs/vgg16.yml"))
    cfg.TRAIN.SCALES = (600,)
    cfg.TRAIN.MAX_SIZE = 1000
    cfg.TEST.SCALES = (600,)
    cfg.TEST.MAX_SIZE = 1000
    cfg.ANCHOR_SCALES = [4,8,16,32]
    cfg.ANCHOR_RATIOS = [0.5,1,2]
    cfg.MAX_NUM_GT_BOXES = 50
    cfg.CUDA = True
    cfg.USE_GPU_NMS = True

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--max-iters",type=int,default=70000)
    p.add_argument("--output",default="output/pa_atf_ossa")
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--decay-at",type=int,default=50000)
    p.add_argument("--save-every",type=int,default=10000)
    p.add_argument("--log-every",type=int,default=100)
    a=p.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    configure()
    cfg.TRAIN.USE_FLIPPED=True
    loaders=[]
    for name,source in [("ossa_rgb_train",True),("ossa_ir_train",False)]:
        imdb,db,ratios,indices=combined_roidb(name)
        assert len(db)>0
        if not source: assert all(len(x["boxes"])==0 for x in db)
        ds=roibatchLoader(db,ratios,indices,1,imdb.num_classes,training=source)
        loaders.append(torch.utils.data.DataLoader(ds,batch_size=1,shuffle=True,num_workers=0))
        print(name,len(ds),flush=True)
    model=vgg16(("__background__","vehicle"),pretrained=True)
    model.create_architecture()
    model.cuda().train()
    groups=[{"params":[v],"lr":a.lr*(cfg.TRAIN.DOUBLE_BIAS+1) if "bias" in k else a.lr,
             "weight_decay":(cfg.TRAIN.WEIGHT_DECAY if "bias" not in k or cfg.TRAIN.BIAS_DECAY else 0)}
             for k,v in model.named_parameters() if v.requires_grad]
    opt=torch.optim.SGD(groups,momentum=cfg.TRAIN.MOMENTUM)
    iters=[iter(x) for x in loaders]
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    def take(i):
        try: batch=next(iters[i])
        except StopIteration:
            iters[i]=iter(loaders[i]); batch=next(iters[i])
        return [x.cuda().float() if j!=3 else x.cuda().long() for j,x in enumerate(batch)]
    for step in range(1,a.max_iters+1):
        if step==a.decay_at+1:
            for g in opt.param_groups: g["lr"]*=.1
        s,t=take(0),take(1)
        assert s[4].item()==1 and t[4].item()==0 and t[3].item()==0
        if s[3].item()==0: raise RuntimeError("Source crop has no valid GT")
        opt.zero_grad(set_to_none=True)
        v=model(*s,*t)
        loss=sum(x.mean() for x in v[3:7])+.7*sum(x.mean() for x in v[8:12])+.1*v[12].mean()
        if not torch.isfinite(loss): raise RuntimeError("Non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        opt.step()
        if step==1 or step%a.log_every==0: print("iter %d/%d loss %.6f"%(step,a.max_iters,loss.item()),flush=True)
        if step%a.save_every==0 or step==a.max_iters:
            path=out/("model_final.pth" if step==a.max_iters else "iter_%07d.pth"%step)
            torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"iteration":step,"pooling_mode":cfg.POOLING_MODE,"class_agnostic":False},path)
            print("Saved",path,flush=True)
if __name__=="__main__": main()
