"""Binary leaf-image input gate, using frozen trained model embeddings.
The classifier is separate from the 38-way disease head. Gate parameters are
learned from data and stored as safe numeric arrays (not pickle objects).
"""
import hashlib, os
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
import model

ROOT=Path(__file__).resolve().parent
GATE_FILE=Path(os.getenv("LEAF_GATE_PATH",str(ROOT/"models/leaf_gate/gate.npz")))
_gate=None

def fingerprint(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def rgb_image(im):
    return ImageOps.exif_transpose(im).convert("RGB")

def quality_score(im):
    a=np.asarray(rgb_image(im).convert("L").resize((256,256),Image.Resampling.BILINEAR),dtype=np.float32)
    z=a[1:-1,1:-1]*-4+a[:-2,1:-1]+a[2:,1:-1]+a[1:-1,:-2]+a[1:-1,2:]
    return float(z.var())

@torch.inference_mode()
def embeddings(images, network, processor, device):
    batch=processor(images=[rgb_image(i) for i in images],return_tensors="pt")
    z=network.mobilenet_v2(pixel_values=batch["pixel_values"].to(device),return_dict=True).pooler_output
    return z.cpu().numpy().astype(np.float32)

def load_gate():
    global _gate
    if _gate is None:
        with np.load(GATE_FILE,allow_pickle=False) as data:
            params={k:data[k] for k in data.files}
        if str(params["model_sha"].item())!=fingerprint(model.MODEL_DIR/"model.safetensors"):
            raise RuntimeError("Leaf gate was trained against a different disease backbone.")
        _gate=params
    return _gate

def scores(z, params):
    v=((z-params["mean"])/params["scale"])@params["coef"]+params["intercept"]
    return 1/(1+np.exp(-np.clip(v,-60,60)))

def validate(im):
    params=load_gate()
    if min(im.size)<80:
        return {"accepted":False,"reason":"image_quality","message":"Please upload a larger, clear leaf photograph (at least 80 pixels in each direction)."}
    sharpness=quality_score(im)
    if sharpness<float(params["blur_threshold"]):
        return {"accepted":False,"reason":"image_quality","message":"This image is too blurry or lacks detail. Please retake a clear photograph of one leaf."}
    with model.LOCK:
        network,processor=model.load()
        z=embeddings([im],network,processor,"cpu")
    score=float(scores(z,params)[0])
    if score<float(params["threshold"]):
        return {"accepted":False,"reason":"not_leaf","message":"This does not look like a valid leaf photograph. Please upload a clear close-up of one leaf.","leaf_score":score}
    return {"accepted":True,"leaf_score":score}

