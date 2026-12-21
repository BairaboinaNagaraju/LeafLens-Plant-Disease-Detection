"""Copy explicit split manifests of relative image paths; preserve physical-leaf groups."""
import argparse,shutil
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--images",type=Path,required=True);p.add_argument("--out",type=Path,default=Path("data"))
    for s in ("train","val","test"):p.add_argument("--"+s,type=Path,required=True)
    a=p.parse_args();root=a.images.resolve()
    if a.out.exists() and any(a.out.iterdir()):raise ValueError("Output directory must be empty")
    seen=set();plan=[]
    for split in ("train","val","test"):
        for line in getattr(a,split).read_text().splitlines():
            if not line.strip():continue
            rel=Path(line.strip());src=(root/rel).resolve()
            if not src.is_relative_to(root) or not src.is_file():raise ValueError(f"Invalid image: {rel}")
            if src in seen:raise ValueError(f"Repeated image: {rel}")
            seen.add(src);plan.append((src,a.out/split/src.parent.name/src.name))
    for src,dst in plan:
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    print(f"Prepared {len(plan)} images; ensure manifests also preserve physical-leaf groups.")
if __name__=="__main__":main()
