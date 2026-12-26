import csv,io,unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image,ImageFilter
from app import app
ROOT=Path(__file__).resolve().parents[1]

def image_file(im):
    b=io.BytesIO();im.save(b,format="PNG");b.seek(0)
    return {"leaf":(b,"input.png")}

class Tests(unittest.TestCase):
    def setUp(self):self.client=app.test_client()
    def test_index(self):
        r=self.client.get("/")
        self.assertIn(b"LeafLens",r.data)
        self.assertIn(b"Non-leaf",r.data)
    def test_missing(self):self.assertEqual(self.client.post("/analyze").status_code,400)
    def test_invalid(self):self.assertEqual(self.client.post("/analyze",data={"leaf":(io.BytesIO(b"bad"),"bad.png")}).status_code,400)
    def test_health(self):
        r=self.client.get("/health");self.assertEqual(r.status_code,200)
        self.assertEqual(r.json["classes"],38);self.assertEqual(r.json["leaf_validation"],"ready")
    def test_blank_green_never_predicts(self):
        with patch("app.predict",side_effect=AssertionError("rejected image reached prediction")) as pred:
            r=self.client.post("/analyze",data=image_file(Image.new("RGB",(256,256),"green")))
            self.assertEqual(r.status_code,422)
            self.assertNotIn("disease",r.json);pred.assert_not_called()
    def test_gate_rejection_never_predicts(self):
        with patch("app.validate",return_value={"accepted":False,"reason":"not_leaf","message":"invalid leaf"}),patch("app.predict") as pred:
            r=self.client.post("/analyze",data=image_file(Image.new("RGB",(256,256),"blue")))
            self.assertEqual(r.status_code,422);self.assertEqual(r.json["reason"],"not_leaf");pred.assert_not_called()
    def test_gate_unavailable_fails_closed(self):
        with patch("app.validate",side_effect=RuntimeError("gate unavailable")),patch("app.predict") as pred:
            r=self.client.post("/analyze",data=image_file(Image.new("RGB",(256,256),"blue")))
            self.assertEqual(r.status_code,503);pred.assert_not_called()
    def test_held_out_leaf(self):
        path=next(iter(sorted((ROOT/"data/test/Apple___healthy").glob("*"))))
        with Image.open(path) as im:r=self.client.post("/analyze",data=image_file(im.convert("RGB")))
        self.assertEqual(r.status_code,200,r.data[:500]);self.assertEqual(r.json["leaf_validation"],"passed")
        self.assertEqual(len(r.json["top"]),3);self.assertTrue(r.json["heatmap"].startswith("data:image/png;base64,"))
    def test_held_out_nonleaf(self):
        manifest=ROOT/"data/leaf_gate/nonleaf_manifest.csv"
        with manifest.open(encoding="utf-8") as f:
            rows=list(csv.DictReader(f))
        for cat in ("car","dog","laptop"):
            row=next((r for r in rows if r["split"]=="test" and r["category"]==cat),None)
            if not row:continue
            with self.subTest(category=cat):
                path=ROOT/"data/leaf_gate/nonleaf/test"/(row["openimages_id"]+".jpg")
                with Image.open(path) as im:r=self.client.post("/analyze",data=image_file(im.convert("RGB")))
                self.assertEqual(r.status_code,422,r.data[:400]);self.assertNotIn("disease",r.json)
if __name__=="__main__":unittest.main()

