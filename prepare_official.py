from pathlib import Path
import json, random, zipfile, shutil
from collections import defaultdict, Counter
app=Path(__file__).resolve().parent
source=app/"PlantVillage"
data=app/"data"
leaf_map=json.loads((source/"leaf-map.json").read_text(encoding="utf-8"))
def read_manifest(filename):
    return [s.strip() for s in (source/filename).read_text(encoding="utf-8").splitlines() if s.strip()]
train=read_manifest("color_train.txt")
test=read_manifest("color_test.txt")
def label(path):
    p=Path(path)
    if len(p.parts)!=4 or p.parts[:2]!=("raw","color") or p.is_absolute() or ".." in p.parts:raise ValueError(f"Unexpected path: {path}")
    return p.parts[2]
def leaf_id(path):
    cls=label(path)
    identifier=Path(path).name.replace("_final_masked","").split("___")[-1].split("copy")[0]
    identifier=Path(identifier).stem.strip().lower()
    match=leaf_map.get(identifier,[])
    if isinstance(match,str):match=[match]
    if len(match)==1:return str(match[0])
    for item in match:
        if cls in str(item):return str(item)
    return f"{cls}/fallback_{identifier}"
train_ids=set(map(leaf_id,train));test_ids=set(map(leaf_id,test))
overlap=train_ids & test_ids
before=len(train)
train=[p for p in train if leaf_id(p) not in overlap]
excluded=before-len(train)
assert set(map(leaf_id,train)).isdisjoint(test_ids)
print(f"Excluded {excluded} training images from {len(overlap)} overlapping leaf groups; official test unchanged",flush=True)
if set(train)&set(test):raise ValueError("Image overlap in official splits")
groups=defaultdict(set)
for p in train:groups[label(p)].add(leaf_id(p))
rng=random.Random(42);val_ids=set()
for cls,ids in sorted(groups.items()):
    ids=sorted(ids);rng.shuffle(ids)
    if len(ids)<2:raise ValueError(f"Insufficient groups: {cls}")
    val_ids.update(ids[:max(1,min(len(ids)-1,round(.15*len(ids))))])
plan={"train":[p for p in train if leaf_id(p) not in val_ids],"val":[p for p in train if leaf_id(p) in val_ids],"test":test}
assert set(map(leaf_id,plan["train"])).isdisjoint(map(leaf_id,plan["val"]))
if len(groups)!=38 or any(set(map(label,paths))!=set(groups) for paths in plan.values()):raise ValueError("Expected all 38 classes in each split")
if data.exists() and any(x.name != "split_report.json" for x in data.iterdir()):raise ValueError("Data directory contains existing data; refusing to overwrite")
with zipfile.ZipFile(source/"data.zip") as z:
    members={n.replace("\\","/"):n for n in z.namelist()}
    for split,paths in plan.items():
        for j,path in enumerate(paths,1):
            member=members.get(path)
            if not member:
                candidates=[v for k,v in members.items() if k.endswith("/"+path)]
                if len(candidates)!=1:raise ValueError("Missing or ambiguous archive member "+path)
                member=candidates[0]
            dst=data/split/label(path)/(f"{j:06d}"+Path(path).suffix.lower())
            dst.parent.mkdir(parents=True,exist_ok=True)
            with z.open(member) as src,dst.open("wb") as dest:shutil.copyfileobj(src,dest)
            if j%1000==0:print(split,j,"/",len(paths),flush=True)
report={"source":"https://huggingface.co/datasets/mohanty/PlantVillage","splits":{s:len(v) for s,v in plan.items()},"classes":len(groups),"leaf_group_overlap":0,"overlapping_source_groups":len(overlap),"excluded_training_images":excluded,"grouping":"Published map and deterministic split of training leaf groups; author fallback for unmatched IDs."}
(data/"split_report.json").write_text(json.dumps(report,indent=2));print(report,flush=True)

