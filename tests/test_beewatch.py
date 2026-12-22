"""Модульные проверки и опциональный запуск реальной модели."""
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from beewatch.analytics import activity_report
from beewatch.assets import MODEL, DEMO, checksum
from beewatch.detector import BeeDetector, annotate, decode, letterbox
from beewatch.media import video_samples, analyze_samples, load_image

def rows(counts):
    return [{"time_s": i, "bee_count": n, "mean_confidence": None} for i, n in enumerate(counts)]

class ActivityTests(unittest.TestCase):
    def test_sustained_drop(self):
        df = activity_report(rows([10, 10, 10, 10, 10, 4, 4, 4, 10]))
        self.assertEqual(df.low_activity.tolist(), [False] * 7 + [True, False])
        self.assertEqual(df.baseline.iloc[-1], 10)
        self.assertEqual(df.drop_threshold.iloc[-1], 6)

    def test_single_dip_no_alert(self):
        self.assertFalse(activity_report(rows([10]*5+[1,10,10])).low_activity.any())

    def test_zero_and_short_baseline(self):
        for counts in [[0]*8, [4, 3]]:
            df=activity_report(rows(counts))
            self.assertTrue(df.baseline.isna().all())
            self.assertFalse(df.low_activity.any())

    def test_empty(self):
        with self.assertRaises(ValueError):
            activity_report([])

class VisionTests(unittest.TestCase):
    def test_letterbox(self):
        x, scale, left, top = letterbox(np.zeros((320,640,3), np.uint8))
        self.assertEqual(x.shape,(1,640,640,3))
        self.assertEqual((scale,left,top),(1.,0,160))
        self.assertAlmostEqual(float(x[0,0,0,0]),114/255,places=5)

    def test_decode_nms_and_inverse_coordinates(self):
        out = np.zeros((1,5,8400),np.float32)
        out[0,:,0] = [.5,.5,.2,.2,.9]
        out[0,:,1] = [.5,.5,.2,.2,.8]
        out[0,:,2] = [.2,.5,.1,.1,.1]
        ds = decode(out, (320,640,3), 1.,0,160)
        self.assertEqual(len(ds),1)
        self.assertEqual((ds[0].x1,ds[0].y1,ds[0].x2,ds[0].y2),(256,96,384,224))

    def test_invalid_photo(self):
        with self.assertRaises(ValueError):
            load_image(b"invalid image")

    def test_photo_decode(self):
        frame = np.zeros((80,120,3),np.uint8)
        ok, enc = cv2.imencode(".png",frame)
        self.assertTrue(ok)
        self.assertEqual(load_image(enc.tobytes()).shape,frame.shape)

    def test_video_sampling(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"test.avi"
            out=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),10,(64,48))
            self.assertTrue(out.isOpened())
            for _ in range(24):
                out.write(np.zeros((48,64,3),np.uint8))
            out.release()
            vals=list(video_samples(path,period_s=.5,max_samples=3))
            self.assertEqual(len(vals),3)
            self.assertAlmostEqual(vals[1][0],.8,places=2)

@unittest.skipUnless(MODEL.path.exists() and DEMO.path.exists(),"Скачайте модель и demo для реального теста")
class IntegrationTest(unittest.TestCase):
    def test_real_model_on_demo(self):
        self.assertEqual(checksum(MODEL.path), MODEL.digest)
        self.assertEqual(checksum(DEMO.path), DEMO.digest)
        detector = BeeDetector(MODEL.path)
        vals, previews=analyze_samples(video_samples(DEMO.path,period_s=5,max_samples=3),detector,.35)
        self.assertEqual(len(vals),3)
        self.assertGreater(vals[0]["bee_count"],10)
        self.assertGreater(previews[0][1].size,0)
        self.assertFalse(activity_report(vals).empty)

if __name__ == "__main__":
    unittest.main()
