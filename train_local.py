"""Train a baseline CNN or fine-tune MobileNetV2 with explicit leaf-group splits."""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets,transforms
from transformers import AutoModelForImageClassification,AutoImageProcessor
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,precision_recall_fscore_support
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True,help="train/val/test class folders, split by physical leaf")
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--lr",type=float,default=5e-4)
    p.add_argument("--model",choices=["transfer","baseline"],default="transfer")
    p.add_argument("--out",type=Path,default=Path("models/trained"))
    p.add_argument("--reports",type=Path,default=Path("reports/heldout"))
    return p.parse_args()

class Baseline(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(64,128,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(128,n))
    def forward(self,x):return self.layers(x)

def run():
    a=cli()
    if a.epochs<1:raise ValueError("epochs must be >=1")
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(2)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prep=AutoImageProcessor.from_pretrained("google/mobilenet_v2_1.0_224", use_fast=False)
    norm=transforms.Normalize(prep.image_mean,prep.image_std)
    aug=transforms.Compose([transforms.RandomResizedCrop(224,scale=(.75,1.0)),transforms.RandomHorizontalFlip(),transforms.RandomRotation(20),transforms.ColorJitter(brightness=.15,contrast=.15),transforms.ToTensor(),norm])
    ev=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),norm])
    sets={s:datasets.ImageFolder(a.data/s,transform=aug if s=="train" else ev) for s in ("train","val","test")}
    classes=sets["train"].classes
    if any(d.classes!=classes for d in sets.values()):raise ValueError("All splits must contain the same class folders")
    loaders={s:DataLoader(ds,batch_size=a.batch_size,shuffle=s=="train",num_workers=2,pin_memory=device.type=="cuda",persistent_workers=True) for s,ds in sets.items()}
    if a.model=="transfer":
        m=AutoModelForImageClassification.from_pretrained("google/mobilenet_v2_1.0_224",num_labels=len(classes),id2label={i:v for i,v in enumerate(classes)},label2id={v:i for i,v in enumerate(classes)},ignore_mismatched_sizes=True)
        forward=lambda x:m(pixel_values=x).logits
    else:
        m=Baseline(len(classes));forward=lambda x:m(x)
    m.to(device);opt=torch.optim.AdamW(m.parameters(),lr=a.lr);criterion=nn.CrossEntropyLoss();scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    best=-1;history=[]
    a.out.mkdir(parents=True,exist_ok=True);a.reports.mkdir(parents=True,exist_ok=True)
    def evaluate(split):
        m.eval();ys=[];ps=[]
        with torch.no_grad():
            for x,y in loaders[split]:
                ps.extend(forward(x.to(device)).argmax(1).cpu().tolist());ys.extend(y.tolist())
        return ys,ps
    for epoch in range(a.epochs):
        m.train();losses=[]
        if a.model=="transfer":
            for param in m.base_model.parameters():param.requires_grad_(epoch>=1)
            if epoch==0:m.base_model.eval()
        for step,(x,y) in enumerate(loaders["train"],1):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",enabled=device.type=="cuda"):
                loss=criterion(forward(x.to(device,non_blocking=True)),y.to(device,non_blocking=True))
            scaler.scale(loss).backward();scaler.step(opt);scaler.update();losses.append(loss.item())
            if step==1 or step%100==0:print(f"{a.model} epoch {epoch+1}/{a.epochs} batch {step}/{len(loaders['train'])} loss {loss.item():.4f}",flush=True)
        ys,ps=evaluate("val");score=accuracy_score(ys,ps)
        history.append({"epoch":epoch+1,"loss":float(np.mean(losses)),"validation_accuracy":score});print(history[-1],flush=True)
        if score>best:
            best=score;torch.save(m.state_dict(),a.out/"best_state.pt")
    m.load_state_dict(torch.load(a.out/"best_state.pt",map_location=device,weights_only=True))
    if a.model=="transfer":m.save_pretrained(a.out,safe_serialization=True);prep.save_pretrained(a.out)
    ys,ps=evaluate("test");labels=list(range(len(classes)))
    p,r,f,_=precision_recall_fscore_support(ys,ps,labels=labels,average="macro",zero_division=0)
    metrics={"model":a.model,"test_count":len(ys),"accuracy":accuracy_score(ys,ps),"macro_precision":p,"macro_recall":r,"macro_f1":f,"val_best_accuracy":best,"history":history}
    (a.reports/"metrics.json").write_text(json.dumps(metrics,indent=2))
    (a.reports/"classification_report.txt").write_text(classification_report(ys,ps,labels=labels,target_names=classes,zero_division=0))
    matrix=confusion_matrix(ys,ps,labels=labels);np.savetxt(a.reports/"confusion_matrix.csv",matrix,delimiter=",",fmt="%d")
    (a.reports/"labels.json").write_text(json.dumps(classes,indent=2))
    fig,ax=plt.subplots(figsize=(15,13));im=ax.imshow(matrix,cmap="Greens");ax.set_xticks(labels,classes,rotation=90,fontsize=6);ax.set_yticks(labels,classes,fontsize=6);ax.set_xlabel("Predicted");ax.set_ylabel("True");fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(a.reports/"confusion_matrix.png",dpi=150);plt.close(fig)
    print(metrics)
if __name__=="__main__":run()

