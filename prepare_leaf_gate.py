"""Build a local, reproducible non-leaf set from Open Images V7 human-verified labels.
Images kept private; source IDs and metadata preserved. No raw images distributed."""
import csv, collections, concurrent.futures as cf, io, json, random, urllib.request, time
from pathlib import Path
from PIL import Image, ImageOps
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data'/'leaf_gate'
OUT.mkdir(parents=True,exist_ok=True)
BASE='https://storage.googleapis.com/openimages/v7/'
files={'classes.csv':BASE+'oidv7-class-descriptions.csv','labels.csv':BASE+'oidv7-val-annotations-human-imagelabels.csv'}
def get(url,path):
    if not path.exists():
        tmp=path.with_suffix(path.suffix+'.part')
        print('Downloading',path.name,flush=True)
        urllib.request.urlretrieve(url,tmp)
        tmp.replace(path)
for name,url in files.items():get(url,OUT/name)
names={name.strip().lower():mid for mid,name,*_ in csv.reader((OUT/'classes.csv').open(encoding='utf-8'))}
wanted=['car','dog','cat','human face','laptop','mobile phone','bicycle','building','food','flower','tree','grass','fruit','bird','computer monitor','chair','shoe','book','cup','table','bus','bottle','truck','clock','keyboard','plate','orange','banana','tomato','potted plant','road','house']
ids={names[x]:x for x in wanted if x in names}
leaf=names.get('leaf')
by=collections.defaultdict(list); leaf_ids=set()
with (OUT/'labels.csv').open(encoding='utf-8') as f:
    for row in csv.DictReader(f):
        if row['Confidence']!='1':continue
        mid=row['LabelName']; iid=row['ImageID']
        if mid==leaf:leaf_ids.add(iid)
        if mid in ids:by[ids[mid]].append(iid)
rng=random.Random(20261226)
tasks=[];used=set()
for cat,ls in sorted(by.items()):
    choices=sorted(set(ls)-leaf_ids-used);rng.shuffle(choices)
    for i,iid in enumerate(choices[:26]):
        used.add(iid);split='train' if i<16 else ('val' if i<21 else 'test')
        tasks.append((split,cat,iid))
print('Categories',len(by),'planned negatives',len(tasks),flush=True)
def download(t):
    split,cat,iid=t
    target=OUT/'nonleaf'/split/(iid+'.jpg')
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():return t
    url=f'https://open-images-dataset.s3.amazonaws.com/validation/{iid}.jpg'
    try:
        with urllib.request.urlopen(url,timeout=18) as response: raw=response.read(12*1024*1024+1)
        if len(raw)>12*1024*1024:return None
        im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
        im.thumbnail((640,640))
        if min(im.size)<80:return None
        tmp=target.with_suffix('.part');im.save(tmp,format='JPEG',quality=90);tmp.replace(target)
        return t
    except Exception as e:
        return None
rows=[]
with cf.ThreadPoolExecutor(max_workers=12) as ex:
    for i,r in enumerate(ex.map(download,tasks)):
        if r:rows.append(r)
        if (i+1)%50==0:print('Completed',i+1,'success',len(rows),flush=True)
with (OUT/'nonleaf_manifest.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f);w.writerow(['split','category','openimages_id']);w.writerows(rows)
print('Downloaded:',dict(collections.Counter(r[0] for r in rows)), 'unique',len(rows),flush=True)
if any(sum(r[0]==s for r in rows)<50 for s in ('train','val','test')):raise SystemExit('too few negative examples in one or more splits')

