from io import BytesIO
import base64, os
from flask import Flask, render_template, request, jsonify
from PIL import Image, UnidentifiedImageError
from model import predict, label_name, load
from leaf_gate import validate, load_gate
app=Flask(__name__)
app.config["MAX_CONTENT_LENGTH"]=10*1024*1024
Image.MAX_IMAGE_PIXELS=20_000_000

def data_url(img):
    b=BytesIO(); img.save(b,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(b.getvalue()).decode()

@app.get("/")
def index():
    return render_template("index.html")

@app.get("/health")
def health():
    try:
        m,_=load()
        load_gate()
        return jsonify(status="ok",classes=m.config.num_labels,leaf_validation="ready")
    except Exception:
        return jsonify(status="model unavailable"),503

@app.post("/analyze")
def analyze():
    f=request.files.get("leaf")
    if not f: return jsonify(error="Choose a JPG, PNG or WebP leaf image."),400
    try:
        image=Image.open(f.stream)
        if image.format not in {"JPEG","PNG","WEBP"}: raise ValueError()
        if image.width*image.height>20_000_000: raise ValueError()
        image.load()
    except (UnidentifiedImageError,ValueError,OSError,Image.DecompressionBombError):
        return jsonify(error="Invalid image or image too large (maximum 20 megapixels)."),400
    try:
        check=validate(image)
        if not check["accepted"]:
            return jsonify(error=check["message"],reason=check["reason"]),422
        r=predict(image)
    except Exception:
        app.logger.exception("Inference failed")
        return jsonify(error="Model could not complete the prediction. Please try again."),503
    crop,disease=label_name(r["label"])
    return jsonify(crop=crop,disease=disease,confidence=r["confidence"],uncertain=r["confidence"]<.85,leaf_validation="passed",
        top=[{"crop":label_name(l)[0],"disease":label_name(l)[1],"confidence":p} for l,p in r["top"]],
        recommendation=r["advice"],seconds=round(r["seconds"],3),view=data_url(r["view"]),heatmap=data_url(r["overlay"]))

@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image file is too large (maximum 10 MB)."),413

if __name__=="__main__":
    app.run(host="127.0.0.1",port=int(os.getenv("PORT","7860")))
