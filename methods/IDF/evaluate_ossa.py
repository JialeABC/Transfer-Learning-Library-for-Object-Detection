"""IDF OSSA evaluation: run from project root."""
import argparse
import json
import os
import random
from pathlib import Path
from collections import defaultdict
import numpy as np

def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

def load_gt(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    cats = [c["id"] for c in data["categories"] if c["name"].lower() == "vehicle"]
    if len(cats) != 1:
        raise ValueError("Expected exactly one vehicle category")
    images = {int(i["id"]): i for i in data["images"]}
    gt = defaultdict(list)
    for a in data["annotations"]:
        if a["category_id"] != cats[0] or a.get("iscrowd", 0) or a.get("ignore", 0):
            continue
        x,y,w,h = map(float,a["bbox"])
        if w > 0 and h > 0:
            gt[int(a["image_id"])].append([x,y,x+w,y+h])
    return images, gt, cats[0]

def infer(a, images, cat, path):
    import _init_paths
    import torch
    from generate_pseudo_labels import configure
    from model.utils.config import cfg
    from roi_data_layer.roidb import combined_roidb
    from roi_data_layer.roibatchLoader import roibatchLoader
    from IDF.vgg16 import vgg16
    from model.rpn.bbox_transform import bbox_transform_inv, clip_boxes
    from torchvision.ops import nms
    configure()
    cfg.TRAIN.USE_FLIPPED = False
    cfg.CUDA = True
    cfg.TEST.RPN_POST_NMS_TOP_N = 300
    cfg.TEST.NMS = 0.5
    imdb, roidb, ratios, indices = combined_roidb("ossa_ir_val", False)
    assert tuple(imdb.classes) == ("__background__", "vehicle"), imdb.classes
    ids = [int(x) for x in imdb.image_index]
    if len(ids) != len(images) or set(ids) != set(images):
        raise ValueError("Dataset image IDs do not match GT JSON")
    ckpt = torch.load(str(a.weights), map_location="cpu")
    agnostic = bool(ckpt.get("class_agnostic", False))
    model = vgg16(imdb.classes, pretrained=False, class_agnostic=agnostic)
    model.create_architecture()
    model.load_state_dict(ckpt["model"], strict=True)
    cfg.POOLING_MODE = ckpt.get("pooling_mode", cfg.POOLING_MODE)
    del ckpt
    model.cuda().eval()
    dataset = roibatchLoader(roidb, ratios, indices, 1, imdb.num_classes,
                             training=False, normalize=False)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    predictions = []
    seen = []
    with torch.no_grad():
        for i, data in enumerate(loader):
            im = data[0].float().cuda()
            info = data[1].float().cuda()
            # No validation labels enter the model.
            dummy = im.new_zeros((1,1,5))
            count = torch.zeros(1, dtype=torch.long, device=im.device)
            rois, prob, delta = model(im, info, dummy, count, dummy, count, False)[:3]
            boxes = rois[:,:,1:5]
            if cfg.TEST.BBOX_REG:
                if cfg.TRAIN.BBOX_NORMALIZE_TARGETS_PRECOMPUTED:
                    delta = (delta.reshape(-1,4)*delta.new_tensor(cfg.TRAIN.BBOX_NORMALIZE_STDS)
                             +delta.new_tensor(cfg.TRAIN.BBOX_NORMALIZE_MEANS)).reshape_as(delta)
                boxes = clip_boxes(bbox_transform_inv(boxes,delta,1),info,1)
            boxes = boxes[0] / float(info[0,2])
            if cfg.TEST.BBOX_REG and not agnostic:
                boxes = boxes[:,4:8]
            scores = prob[0,:,1]
            valid = (scores >= .001) & torch.isfinite(scores) & torch.isfinite(boxes).all(dim=1)
            boxes, scores = boxes[valid], scores[valid]
            image_id = ids[i]
            meta = images[image_id]
            # Convert inclusive Faster R-CNN coordinates to half-open COCO boxes.
            boxes[:,2:] += 1
            boxes[:,0::2].clamp_(0, float(meta["width"]))
            boxes[:,1::2].clamp_(0, float(meta["height"]))
            valid = (boxes[:,2]>boxes[:,0]) & (boxes[:,3]>boxes[:,1])
            boxes, scores = boxes[valid], scores[valid]
            keep = nms(boxes,scores,.5)[:300]
            for b,s in zip(boxes[keep].cpu().tolist(),scores[keep].cpu().tolist()):
                x,y,x2,y2=b
                predictions.append(dict(image_id=image_id,category_id=cat,bbox=[x,y,x2-x,y2-y],score=s))
            seen.append(image_id)
            if (i+1)%100==0 or i+1==len(ids):
                print(f"Inference: {i+1}/{len(ids)}",flush=True)
    if seen != ids:
        raise RuntimeError("Incomplete inference")
    save(path,dict(image_ids=seen,predictions=predictions,score_threshold=.001,max_detections=300))
    print("Predictions saved:",path)

def match(pred, gt, threshold, conf):
    used = {k:np.zeros(len(v),dtype=bool) for k,v in gt.items()}
    arrays = {k:np.asarray(v,dtype=float).reshape(-1,4) for k,v in gt.items()}
    tp, fp, matched = [], [], []
    for p in sorted(pred,key=lambda p:-p["score"]):
        if p["score"] < conf:
            continue
        k=int(p["image_id"])
        x,y,w,h=p["bbox"]
        b=np.array([x,y,x+w,y+h])
        g=arrays.get(k)
        ok=False
        if g is not None and len(g):
            inter=np.maximum(np.minimum(g[:,2:],b[2:])-np.maximum(g[:,:2],b[:2]),0).prod(axis=1)
            union=(g[:,2:]-g[:,:2]).prod(axis=1)+w*h-inter
            iou=inter/np.maximum(union,1e-12)
            j=int(iou.argmax())
            if iou[j]>=threshold and not used[k][j]:
                used[k][j]=True
                matched.append(float(iou[j]))
                ok=True
        tp.append(int(ok))
        fp.append(int(not ok))
    return np.array(tp),np.array(fp),matched

def ap(pred,gt,t):
    n=sum(map(len,gt.values()))
    tp,fp,_=match(pred,gt,t,.001)
    r=np.r_[0,np.cumsum(tp)/n,1]
    p=np.r_[0,np.cumsum(tp)/np.maximum(np.cumsum(tp+fp),1),0]
    p=np.maximum.accumulate(p[::-1])[::-1]
    return float(np.sum(np.diff(r)*p[1:]))

def metrics(pred,gt,conf,out):
    n=sum(map(len,gt.values()))
    if not n: raise ValueError("No valid ground truth")
    t,f,ious=match(pred,gt,.5,conf)
    tp,fp=int(t.sum()),int(f.sum())
    p=tp/max(tp+fp,1)
    r=tp/n
    aps=[ap(pred,gt,i/100) for i in range(50,100,5)]
    result=dict(Precision=p,Recall=r,mAP50=aps[0],mAP75=aps[5],
                mAP50_95=float(np.mean(aps)),F1=2*p*r/max(p+r,1e-12),
                Mean_IoU=float(np.mean(ious)) if ious else 0.,
                TP=tp,FP=fp,FN=n-tp,confidence=conf,matching_iou=.5,
                AP_method="VOC continuous integral",GT=n)
    save(out,result)
    print("\n========== Paper results (%) ==========")
    for k in ("Precision","Recall","mAP50","mAP75","mAP50_95","F1","Mean_IoU"):
        print(f"{k:12s}: {result[k]*100:.2f}%")
    print(f"TP={tp}, FP={fp}, FN={n-tp}")

def visualize(a,images,gt,pred):
    import cv2
    by_image=defaultdict(list)
    for p in pred:
        if p["score"]>=a.vis_conf:
            by_image[int(p["image_id"])].append(p)
    out=a.output_dir/"visualizations"/f"random_conf_{a.vis_conf:g}"
    out.mkdir(parents=True,exist_ok=True)
    chosen=random.Random(a.vis_seed).sample(sorted(images),min(a.vis_max_images,len(images)))
    for k in chosen:
        name=Path(images[k]["file_name"])
        candidates=[a.image_dir/name,a.image_dir/name.name,a.image_dir.parent/name]
        path=next((p for p in candidates if p.is_file()),None)
        if path is None: raise FileNotFoundError(str(candidates))
        im=cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),cv2.IMREAD_COLOR)
        if im is None: raise ValueError(f"Cannot decode {path}")
        if im.shape[:2] != (images[k]["height"],images[k]["width"]):
            raise ValueError(f"Image size mismatch: {path}")
        def draw(b,color,label):
            x,y,x2,y2=map(lambda v:int(round(v)),b)
            cv2.rectangle(im,(x,y),(x2-1,y2-1),color,2)
            cv2.putText(im,label,(x,max(12,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1)
        for b in gt.get(k,[]): draw(b,(0,255,0),"GT")
        for p in by_image[k]:
            x,y,w,h=p["bbox"]
            draw([x,y,x+w,y+h],(0,0,255),f'{p["score"]:.2f}')
        ok,buf=cv2.imencode(".png",im)
        if not ok: raise RuntimeError("PNG encoding failed")
        buf.tofile(str(out/f"{k}_{name.stem}.png"))
    print(f"Visualizations: {len(chosen)} images -> {out}")

def main():
    root=Path(os.environ.get("OSSA_DATASET_ROOT",r"D:\Deeplearning_code\yolov8\OSSA\dataset"))
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["all","infer","metrics","visualize","report"],default="all")
    p.add_argument("--weights",type=Path,default=Path("output/idf_ossa/model_final.pth"))
    p.add_argument("--gt-json",type=Path,default=root/"annotations"/"ir_val.json")
    p.add_argument("--image-dir",type=Path,default=root/"ir_val")
    p.add_argument("--output-dir",type=Path,default=Path("output/idf_ossa/evaluation_final"))
    p.add_argument("--conf",type=float,default=.25)
    p.add_argument("--vis-conf",type=float,default=.25)
    p.add_argument("--vis-max-images",type=int,default=100)
    p.add_argument("--vis-seed",type=int,default=42)
    a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True)
    images,gt,cat=load_gt(a.gt_json)
    print("Images:",len(images),"GT:",sum(map(len,gt.values())))
    path=a.output_dir/"predictions.json"
    if a.mode in ("all","infer"): infer(a,images,cat,path)
    if a.mode=="infer": return
    payload=json.loads(path.read_text(encoding="utf-8"))
    if sorted(payload["image_ids"])!=sorted(images):
        raise ValueError("Prediction image IDs do not match GT")
    pred=payload["predictions"]
    if any(int(x["image_id"]) not in images or x["category_id"]!=cat for x in pred):
        raise ValueError("Invalid prediction image/category ID")
    if a.mode in ("all","metrics","report"):
        metrics(pred,gt,a.conf,a.output_dir/"evaluation_results.json")
    if a.mode in ("all","visualize","report"):
        visualize(a,images,gt,pred)

if __name__=="__main__":
    main()
