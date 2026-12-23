import _init_paths
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from model.utils.config import cfg, cfg_from_file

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


RCNN_NMS_THRESHOLD = 0.5
MAX_DETECTIONS = 300
PSEUDO_CONF = 0.8

def train_source(args):
    from roi_data_layer.roidb import combined_roidb
    from roi_data_layer.roibatchLoader import roibatchLoader
    from model.faster_rcnn.vgg16 import vgg16
    configure()
    cfg.TRAIN.USE_FLIPPED = True
    imdb, db, ratios, indices = combined_roidb("ossa_rgb_train")
    ds = roibatchLoader(db, ratios, indices, 1, imdb.num_classes, training=True)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=True, num_workers=0)
    model = vgg16(imdb.classes, pretrained=False)
    model.pretrained = True
    model.model_path = str(Path(cfg.ROOT_DIR)/"pretrained_model/vgg16_caffe.pth")
    model.create_architecture()
    model.cuda().train()
    groups = [{"params":[v], "lr":args.lr*(cfg.TRAIN.DOUBLE_BIAS+1) if "bias" in k else args.lr,
               "weight_decay":cfg.TRAIN.WEIGHT_DECAY if "bias" not in k or cfg.TRAIN.BIAS_DECAY else 0}
              for k,v in model.named_parameters() if v.requires_grad]
    opt = torch.optim.SGD(groups, momentum=cfg.TRAIN.MOMENTUM)
    it = iter(loader)
    for step in range(1,args.source_iters+1):
        try: batch = next(it)
        except StopIteration:
            it = iter(loader); batch = next(it)
        im,info,gt,num = [x.cuda() for x in batch[:4]]
        if step == int(args.source_iters*0.7)+1:
            for g in opt.param_groups: g["lr"] *= .1
        opt.zero_grad(set_to_none=True)
        result = model(im,info,gt,num)
        loss = sum(x.mean() for x in result[3:7])
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite source loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        opt.step()
        if step == 1 or step % args.log_every == 0:
            print("Source",step,args.source_iters,"loss",loss.item(),flush=True)
    torch.save(dict(model=model.state_dict(),pooling_mode=cfg.POOLING_MODE,class_agnostic=False),WEIGHTS)

def run_inference():
    import torch
    from generate_pseudo_labels import configure
    from model.utils.config import cfg
    from roi_data_layer.roidb import combined_roidb
    from roi_data_layer.roibatchLoader import roibatchLoader
    from model.faster_rcnn.vgg16 import vgg16
    from model.rpn.bbox_transform import bbox_transform_inv, clip_boxes
    from model.nms.nms_wrapper import nms
    configure()
    cfg.TRAIN.USE_FLIPPED=False
    imdb,db,ratios,indices=combined_roidb("ossa_ir_train",False)
    assert all(len(r["boxes"]) == 0 for r in db), "Target GT leakage"
    dataset=roibatchLoader(db,ratios,indices,1,imdb.num_classes,training=False)
    model=vgg16(imdb.classes,pretrained=False)
    model.create_architecture()
    ck=torch.load(WEIGHTS,map_location="cpu")
    model.load_state_dict({k:v for k,v in ck["model"].items() if k in model.state_dict()},strict=True)
    cfg.POOLING_MODE=ck["pooling_mode"]
    model.cuda().eval()
    cfg.TEST.RPN_POST_NMS_TOP_N=300
    predictions=[]
    image_ids=[]
    with torch.no_grad():
        for i in range(len(dataset)):
            im,info,_,_=dataset[i]
            im=im.unsqueeze(0).cuda()
            info=info.unsqueeze(0).cuda()
            rois,prob,delta,*_=model(im,info,im.new_zeros((1,1,5)),torch.zeros(1,device=im.device,dtype=torch.long))
            boxes=rois[:,:,1:5]
            if cfg.TRAIN.BBOX_NORMALIZE_TARGETS_PRECOMPUTED:
                delta=(delta.reshape(-1,4)*delta.new_tensor(cfg.TRAIN.BBOX_NORMALIZE_STDS)+delta.new_tensor(cfg.TRAIN.BBOX_NORMALIZE_MEANS)).reshape(1,-1,8)
            boxes=clip_boxes(bbox_transform_inv(boxes,delta,1),info,1)[0,:,4:8]/info[0,2]
            scores=prob[0,:,1]
            valid=(scores>=PSEUDO_CONF)&(rois[0,:,3]>rois[0,:,1])&(rois[0,:,4]>rois[0,:,2])
            det=torch.cat((boxes[valid],scores[valid,None]),1)
            det=det[nms(det,RCNN_NMS_THRESHOLD)[:MAX_DETECTIONS]].cpu().numpy()
            image_id=int(imdb.image_id_at(i)); image_ids.append(image_id)
            for x1,y1,x2,y2,score in det:
                predictions.append(dict(image_id=image_id,category_id=1,bbox=[float(x1),float(y1),float(x2-x1+1),float(y2-y1+1)],score=float(score)))
            if (i+1)%100==0: print("Inference",i+1,len(dataset),flush=True)
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    PSEUDO_JSON.write_text(json.dumps(dict(image_ids=image_ids,predictions=predictions,score_threshold=PSEUDO_CONF,max_detections=MAX_DETECTIONS)),encoding="utf-8")
    print("Predictions saved:",PSEUDO_JSON)


def main():
    global WEIGHTS, OUTPUT_DIR, PSEUDO_JSON, PSEUDO_CONF
    p=argparse.ArgumentParser()
    p.add_argument("--source-iters",type=int,default=70000)
    p.add_argument("--source-weights",type=Path)
    p.add_argument("--output",type=Path,default=Path("output/idf_pseudo"))
    p.add_argument("--conf",type=float,default=.8)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--log-every",type=int,default=100)
    args=p.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    if not 0 < args.conf <= 1 or args.source_iters < 1: p.error("Invalid threshold or iteration count")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    OUTPUT_DIR=args.output
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    WEIGHTS=args.source_weights or OUTPUT_DIR/"source_model.pth"
    PSEUDO_JSON=OUTPUT_DIR/"pseudo_labels.json"
    PSEUDO_CONF=args.conf
    if args.source_weights is None: train_source(args)
    if not WEIGHTS.is_file(): raise FileNotFoundError(WEIGHTS)
    run_inference()

if __name__=="__main__": main()
