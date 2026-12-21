import unittest,io
from PIL import Image
from app import app
class Tests(unittest.TestCase):
    def setUp(self):self.client=app.test_client()
    def test_index(self):self.assertIn(b"LeafLens",self.client.get("/").data)
    def test_missing(self):self.assertEqual(self.client.post("/analyze").status_code,400)
    def test_invalid(self):self.assertEqual(self.client.post("/analyze",data={"leaf":(io.BytesIO(b"bad"),"bad.png")}).status_code,400)
    def test_health(self):
        r=self.client.get("/health");self.assertEqual(r.status_code,200);self.assertEqual(r.json["classes"],38)
    def test_inference(self):
        b=io.BytesIO();Image.new("RGB",(256,256),"green").save(b,format="PNG");b.seek(0)
        r=self.client.post("/analyze",data={"leaf":(b,"leaf.png")})
        self.assertEqual(r.status_code,200,r.data[:500]);self.assertEqual(len(r.json["top"]),3);self.assertTrue(r.json["heatmap"].startswith("data:image/png;base64,"));self.assertTrue(0<=r.json["confidence"]<=1)
if __name__=="__main__":unittest.main()
