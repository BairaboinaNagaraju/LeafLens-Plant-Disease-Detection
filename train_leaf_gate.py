"""Train and evaluate a binary input gate while preserving disease-model weights."""
import argparse, collections, csv, json, os, random, time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, roc_auc_score
ROOT=Path(__file__).resolve().parent
os.environ["LEAF_MODEL_DIR"]=str(ROOT/"models/trained")
import model
from leaf_gate import embeddings, fingerprint, quality_score
RNG=random.Random(262026)
OUT=ROOT/"models/leaf_gate"
REPORT=ROOT/"reports/leaf_gate"
DATA=ROOT/"data/leaf_gate"
OUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
device="cuda" if torch.cuda.is_available() else "cpu"
print("Feature extraction on",device,flush=True)
m,p=model.load();m=m.to(device).eval()
def synthetic(seed):
    rng=np.random.default_rng(seed)
    kind=seed%4; a=np.zeros((256,256,3),dtype=np.uint8)
    if kind==0:a[:]=rng.integers(0,256,3,dtype=np.uint8)
    elif kind==1:a=rng.integers(0,256,a.shape,dtype=np.uint8)
    elif kind==2:
        a[:]=rng.integers(0,256,3,dtype=np.uint8)
        a[::8]=rng.integers(0,256,3,dtype=np.uint8)
    else:
        a[:]=rng.integers(0,256,3,dtype=np.uint8)
    im=Image.fromarray(a)
    if kind==3:
        d=ImageDraw.Draw(im)
        for j in range(15):
            x,y=rng.integers(0,220,2); d.rectangle((int(x),int(y),int(x+20),int(y+20)),fill=tuple(int(c) for c in rng.integers(0,256,3)))
        d.text((25,100),"Not a leaf", fill=(255,255,255))
    return im
def read_img(path):
    with Image.open(path) as im:return im.convert("RGB")
def sample(split,lim):
    pos=[]
    for folder in sorted((ROOT/"data"/split).iterdir()):
        if not folder.is_dir():continue
        paths=sorted(x for x in folder.iterdir() if x.suffix.lower() in (".jpg",".jpeg",".png"))
        RNG.shuffle(paths)
        pos.extend(paths[:lim])
    neg=sorted((DATA/"nonleaf"/split).glob("*.jpg"))
    if not pos or len(neg)<50:raise RuntimeError(f"Insufficient {split} data")
    return pos,neg
sets={}
manifest=[]
for split,lim in (("train",24),("val",10),("test",10)):
    pos,neg=sample(split,lim); samples=[(str(f),1,read_img(f)) for f in pos]+[(str(f),0,read_img(f)) for f in neg]
    seedbase={"train":10000,"val":20000,"test":30000}[split]
    samples.extend((f"synthetic:{seedbase+i}",0,synthetic(seedbase+i)) for i in range(40))
    RNG.shuffle(samples)
    feats=[];idx=[];ys=[]; sharp=[]; blurred=[]
    for i in range(0,len(samples),24):
        batch=samples[i:i+24]; imgs=[x[2] for x in batch]
        feats.append(embeddings(imgs,m,p,device))
        for name,y,im in batch:
            idx.append(name);ys.append(y); sharp.append(quality_score(im))
            if y:blurred.append(quality_score(im.resize((256,256)).filter(ImageFilter.GaussianBlur(radius=4))))
        if (i//24+1)%10==0:print(split,i+len(batch),"/",len(samples),flush=True)
    x=np.concatenate(feats);y=np.asarray(ys);s=np.asarray(sharp)
    sets[split]=(x,y,s,np.array(blurred),idx)
    print(split,"positive",int(y.sum()),"negative",int((1-y).sum()),flush=True)
    manifest.extend((split,int(label),name) for name,label in zip(idx,y))
x,y,*_=sets["train"]
scaler=StandardScaler().fit(x)
clf=LogisticRegression(C=.1,max_iter=2000,class_weight="balanced",random_state=42).fit(scaler.transform(x),y)
prob=lambda x:clf.predict_proba(scaler.transform(x))[:,1]
vx,vy,vs,vblur,_=sets["val"]
vp=prob(vx)
thresholds=np.unique(np.r_[np.linspace(0.05,0.999,950),vp])
eligible=[]
for t in thresholds:
    leaf_accept=float(((vp>=t)&(vy==1)).sum()/(vy==1).sum())
    false_accept=float(((vp>=t)&(vy==0)).sum()/(vy==0).sum())
    if false_accept<=.02:eligible.append((leaf_accept,-false_accept,-float(t)))
if eligible:
    best=max(eligible);threshold=-best[2]
else:
    threshold=float(thresholds[np.argmax([(((vp>=t)==vy).mean()) for t in thresholds])])
# Conservative quality threshold: at most 1% rejection on sharp validation leaves.
# Severe blur is simulated, not real-world blur ground truth.
sharp=vs[vy==1]
blur_threshold=float(np.quantile(sharp,.005))
if blur_threshold<0.01:blur_threshold=.01
print("Gate threshold",threshold,"blur threshold",blur_threshold,flush=True)
sha=fingerprint(ROOT/"models/trained/model.safetensors")
params={"mean":scaler.mean_.astype(np.float32),"scale":scaler.scale_.astype(np.float32),
"coef":clf.coef_[0].astype(np.float32),"intercept":clf.intercept_.astype(np.float32),
"threshold":np.array(threshold),"blur_threshold":np.array(blur_threshold),"model_sha":np.array(sha)}
tmp=OUT/"gate_temp.npz";np.savez_compressed(tmp,**params);tmp.replace(OUT/"gate.npz")
def report(split):
    x,y,s,b,names=sets[split];pred=(prob(x)>=threshold).astype(int)
    scores=prob(x)
    cm=confusion_matrix(y,pred,labels=[0,1])
    endpred=((pred==1)&(s>=blur_threshold)).astype(int)
    end=confusion_matrix(y,endpred,labels=[0,1])
    public_neg=np.array([not n.startswith("synthetic:") for n in names]) & (y==0)
    synth=(y==0)&~public_neg
    return {"n":len(y),"n_leaf":int(sum(y)),"n_nonleaf":int(sum(1-y)),
      "gate_confusion_matrix_nonleaf_leaf":cm.tolist(),"gate_accuracy":float(accuracy_score(y,pred)),
      "roc_auc":float(roc_auc_score(y,scores)),"leaf_acceptance":float(pred[y==1].mean()),
      "nonleaf_rejection":float(1-pred[y==0].mean()),
      "natural_nonleaf_rejection":float(1-pred[public_neg].mean()),
      "synthetic_nonleaf_rejection":float(1-pred[synth].mean()),
      "sharp_leaf_quality_rejection":float((s[y==1]<blur_threshold).mean()),
      "simulated_blur_rejection":float((b<blur_threshold).mean()),
      "combined_confusion_matrix_nonleaf_leaf":end.tolist()}
metrics={"schema":1,"method":"frozen trained MobileNetV2 embeddings plus standardized logistic regression",
"threshold":threshold,"blur_threshold":blur_threshold,"model_sha256":sha,
"selection":"Validation false accept <= 2%, maximize leaf acceptance; quality cutoff 0.5th percentile sharp validation leaves",
"negative_source":"Open Images V7 human-verified image labels, selected object categories; synthetic solid/striped/noise/text images",
"limitation":"PlantVillage lab leaves vs curated non-leaf photos; labels not verified at pixel level; field/OOD performance not established.",
"train":report("train"),"validation":report("val"),"test":report("test")}
(REPORT/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
with (REPORT/"sample_manifest.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.writer(f);w.writerow(["split","is_leaf","local_sample"]);w.writerows((s,y,str(Path(n).relative_to(ROOT)) if not n.startswith("synthetic:") else n) for s,y,n in manifest)
print(json.dumps(metrics,indent=2),flush=True)

