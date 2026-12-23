"""IDF adaptation without CycleGAN; online same-domain four-image Mosaic."""
import _init_paths
import argparse, json, random
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from generate_pseudo_labels import configure
from model.utils.config import cfg
from roi_data_layer.roidb import combined_roidb
from IDF.vgg16 import vgg16
from IDF.net_utils import FocalLoss

def initialize(model, path):
    src = torch.load(path, map_location="cpu")["model"]
    dst = model.state_dict()
    copied = []
    for k in dst:
        key = k
        for branch, offset in [(1,0),(2,14),(3,21)]:
            for suffix in ("","_b"):
                prefix = "RCNN_base%d%s." % (branch,suffix)
                if k.startswith(prefix):
                    i, tail = k[len(prefix):].split(".",1)
                    key = "RCNN_base.%d.%s" % (int(i)+offset,tail)
        for head in ("RCNN_top","RCNN_rpn","RCNN_cls_score","RCNN_bbox_pred"):
            if k.startswith(head+"_t."):
                key = head+k[len(head+"_t"):]
        if key in src and dst[k].shape == src[key].shape:
            dst[k] = src[key]
            copied.append(k)
    required = [k for k in dst if k.startswith(("RCNN_base","RCNN_top","RCNN_rpn","RCNN_cls_score","RCNN_bbox_pred")) and k.endswith(("weight","bias"))]
    missing = set(required)-set(copied)
    if missing:
        raise RuntimeError("Missing detector weights: "+str(sorted(missing)))
    model.load_state_dict(dst)
    print("Initialized tensors:",len(copied),flush=True)

def records(name, pseudo=None):
    imdb, db, _, _ = combined_roidb(name, False)
    out = []
    if pseudo is not None:
        assert all(len(r["boxes"]) == 0 for r in db), "Target GT leakage"
        ids = [imdb.image_id_at(i) for i in range(len(db))]
        if set(ids) != set(pseudo["image_ids"]):
            raise ValueError("Pseudo image IDs do not match target dataset")
        byid = {}
        for x in pseudo["predictions"]:
            a,b,w,h = x["bbox"]
            if w > 0 and h > 0:
                byid.setdefault(x["image_id"],[]).append([a,b,a+w-1,b+h-1])
    for i,r in enumerate(db):
        boxes = r["boxes"] if pseudo is None else byid.get(ids[i],[])
        boxes = np.asarray(boxes,dtype=np.float32).reshape(-1,4)
        if len(boxes):
            out.append((r["image"],boxes))
    if not out: raise RuntimeError("No usable labeled images: "+name)
    print(name,"usable images",len(out),flush=True)
    return out

def read(rec):
    im = cv2.imread(rec[0])
    if im is None: raise IOError(rec[0])
    b = rec[1].copy()
    if random.random()<.5:
        im = im[:,::-1].copy()
        b[:,[0,2]] = im.shape[1]-1-b[:,[2,0]]
    return im,b

def sample(pool, mosaic_prob):
    if random.random()<mosaic_prob:
        size=608
        cx,cy=[random.randint(220,388) for _ in range(2)]
        im=np.zeros((size,size,3),np.uint8)
        boxes=[]
        for x,y,w,h in [(0,0,cx,cy),(cx,0,size-cx,cy),(0,cy,cx,size-cy),(cx,cy,size-cx,size-cy)]:
            tile,b=read(random.choice(pool))
            th,tw=tile.shape[:2]
            im[y:y+h,x:x+w]=cv2.resize(tile,(w,h))
            b[:,[0,2]]=b[:,[0,2]]*w/tw+x
            b[:,[1,3]]=b[:,[1,3]]*h/th+y
            b[:,[0,2]]=np.clip(b[:,[0,2]],x,x+w-1)
            b[:,[1,3]]=np.clip(b[:,[1,3]],y,y+h-1)
            boxes.extend(b)
        b=np.asarray(boxes,np.float32).reshape(-1,4)
    else:
        im,b=read(random.choice(pool))
    h,w=im.shape[:2]
    scale=min(600/min(h,w),1000/max(h,w))
    im=cv2.resize(im.astype(np.float32)-cfg.PIXEL_MEANS,(round(w*scale),round(h*scale)))
    b*=scale
    h,w=im.shape[:2]
    b[:,[0,2]]=np.clip(b[:,[0,2]],0,w-1)
    b[:,[1,3]]=np.clip(b[:,[1,3]],0,h-1)
    b=b[(b[:,2]>b[:,0])&(b[:,3]>b[:,1])]
    if not len(b): return sample(pool,0)
    b=b[np.random.permutation(len(b))[:cfg.MAX_NUM_GT_BOXES]]
    gt=np.zeros((1,cfg.MAX_NUM_GT_BOXES,5),np.float32)
    gt[0,:len(b),:4]=b
    gt[0,:len(b),4]=1
    return (torch.from_numpy(im.transpose(2,0,1).copy())[None].float().cuda(),
            torch.tensor([[h,w,scale]],dtype=torch.float32,device="cuda"),
            torch.from_numpy(gt).cuda(),torch.tensor([len(b)],device="cuda"))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source-weights",default="output/idf_pseudo/source_model.pth")
    ap.add_argument("--pseudo",default="output/idf_pseudo/pseudo_labels.json")
    ap.add_argument("--output",default="output/idf_ossa")
    ap.add_argument("--max-iters",type=int,default=70000)
    ap.add_argument("--log-every",type=int,default=100)
    ap.add_argument("--save-every",type=int,default=10000)
    ap.add_argument("--lr",type=float,default=.001)
    ap.add_argument("--decay-at",type=int,default=50000)
    ap.add_argument("--separation-at",type=int,default=20000)
    ap.add_argument("--mosaic-prob",type=float,default=.5)
    ap.add_argument("--seed",type=int,default=42)
    a=ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    configure(); cfg.TRAIN.USE_FLIPPED=False
    source=records("ossa_rgb_train")
    target=records("ossa_ir_train",json.loads(Path(a.pseudo).read_text()))
    model=vgg16(("__background__","vehicle"),pretrained=False)
    model.create_architecture()
    initialize(model,a.source_weights)
    model.cuda().train()
    groups=[dict(params=[v],lr=a.lr*(cfg.TRAIN.DOUBLE_BIAS+1) if "bias" in k else a.lr,
                 weight_decay=cfg.TRAIN.WEIGHT_DECAY if "bias" not in k or cfg.TRAIN.BIAS_DECAY else 0)
            for k,v in model.named_parameters() if v.requires_grad]
    opt=torch.optim.SGD(groups,momentum=cfg.TRAIN.MOMENTUM)
    focal=FocalLoss(class_num=2,gamma=3)
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    def save(name,step):
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),iteration=step,
                        pooling_mode=cfg.POOLING_MODE,class_agnostic=False),out/name)
    def domain(v,label):
        def labels(x): return torch.full((x.size(0),),label,dtype=torch.long,device=x.device)
        return .5*sum(F.cross_entropy(v[i],labels(v[i])) for i in (8,9,10,12,13,14))+.25*focal(v[11],labels(v[11]))
    for step in range(1,a.max_iters+1):
        if step==a.decay_at+1:
            for g in opt.param_groups: g["lr"]*=.1
        sep=step>a.separation_at
        opt.zero_grad(set_to_none=True)
        im,info,gt,n=sample(source,a.mosaic_prob)
        v=model(im,info,gt,n,gt,n,sep)
        ls=sum(x.mean() for x in v[3:7])+domain(v,0)
        if sep: ls=ls+v[15].mean()+v[16].mean()
        if not torch.isfinite(ls): raise RuntimeError("Nonfinite source loss")
        ls.backward()
        sl=ls.item()
        del v,ls,im,info,gt,n
        im,info,gt,n=sample(target,a.mosaic_prob)
        v=model(im,info,torch.zeros_like(gt),torch.zeros_like(n),gt,n,sep,target=True)
        lt=.5*sum(x.mean() for x in v[3:7])+domain(v,1)
        if sep: lt=lt+v[15].mean()+v[16].mean()
        if not torch.isfinite(lt): raise RuntimeError("Nonfinite target loss")
        lt.backward()
        tl=lt.item()
        del v,lt,im,info,gt,n
        torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
        opt.step()
        if step==1 or step%a.log_every==0:
            print("IDF",step,a.max_iters,"source",sl,"target",tl,"total",sl+tl,flush=True)
        if step%a.save_every==0: save("model_%07d.pth"%step,step)
    save("model_final.pth",a.max_iters)
    print("Saved:",out/"model_final.pth")
if __name__=="__main__": main()
