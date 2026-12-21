"""Image classifier and Grad-CAM; model files loaded locally using safe tensors."""
import os, threading, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

torch.set_num_threads(int(os.getenv("LEAF_CPU_THREADS", "4")))
ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path(os.getenv("LEAF_MODEL_DIR", str(ROOT / "models/trained")))
LOCK = threading.RLock()
_model = _processor = None

def load():
    global _model, _processor
    if _model is None:
        _processor = AutoImageProcessor.from_pretrained(MODEL_DIR, local_files_only=True,use_fast=False)
        _model = AutoModelForImageClassification.from_pretrained(MODEL_DIR, local_files_only=True, use_safetensors=True).eval()
    return _model, _processor

def label_name(label):
    crop, _, disease = label.partition("___")
    return crop.replace("_", " "), (disease or "Unknown").replace("_", " ").strip()

def advice(label, confidence):
    if confidence < .85:
        return "Uncertain match. Retake a clear, well-lit photograph of one leaf and seek local agricultural advice."
    if "healthy" in label.lower():
        return "No modeled disease was the strongest match. Continue monitoring the crop; this does not rule out disease."
    return "Inspect other leaves for similar symptoms and seek confirmation from a local agricultural extension specialist before treating the crop. Avoid applying chemicals based solely on this result."

def predict(image):
    # Rebuild the model input view using the processor's own resize/crop,
    # but invert normalization for an anatomically aligned visual.
    with LOCK:
        start = time.perf_counter()
        model, processor = load()
        image = ImageOps.exif_transpose(image).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        x = inputs["pixel_values"].requires_grad_(True)
        conv = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)][-1]
        saved = {}
        def capture(_mod, _inp, out):
            saved["activation"] = out
        handle = conv.register_forward_hook(capture)
        try:
            with torch.enable_grad():
                logits = model(pixel_values=x).logits
                probs = logits.detach().softmax(-1)[0]
                idx = int(probs.argmax())
                act = saved["activation"]
                grad = torch.autograd.grad(logits[0,idx], act)[0]
                cam = torch.relu((grad.mean((2,3),keepdim=True)*act).sum(1))[0].detach().cpu().numpy()
        finally:
            handle.remove()
        mean = np.asarray(processor.image_mean)[:,None,None]
        std = np.asarray(processor.image_std)[:,None,None]
        rgb = np.clip((x[0].detach().cpu().numpy()*std+mean).transpose(1,2,0),0,1)
        view = Image.fromarray(np.uint8(rgb*255))
        cam = cam/(cam.max()+1e-8)
        heat = np.asarray(Image.fromarray(np.uint8(cam*255)).resize(view.size,Image.Resampling.BILINEAR))/255.
        colors = np.stack([np.ones_like(heat),np.clip(2*(1-heat),0,1),np.zeros_like(heat)],axis=-1)
        alpha = .6*heat[...,None]
        overlay = Image.fromarray(np.uint8(np.clip((1-alpha)*rgb+alpha*colors,0,1)*255))
        top = [(model.config.id2label[int(i)], float(p)) for p,i in zip(*probs.topk(3))]
        return {"label":top[0][0], "confidence":top[0][1], "top":top, "advice":advice(*top[0]), "seconds":time.perf_counter()-start, "view":view, "overlay":overlay}

@torch.no_grad()
def classify_batch(images):
    model,processor=load()
    return model(**processor(images=images,return_tensors="pt")).logits.softmax(-1).cpu()
