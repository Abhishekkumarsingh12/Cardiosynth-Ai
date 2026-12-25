import io
import unittest
from pathlib import Path
import tempfile
import numpy as np
from app.config import Settings
from app.utils.csv_ecg import parse_ecg_csv, CSVValidationError
from app.services.ecg_preprocessing_service import prepare_for_classifier
from app.services.ecg_stream_service import stream_signal_chunks,build_stream_source
from app.services.procedural_synthetic_ecg import generate_procedural_strip

class WaveformTest(unittest.TestCase):
    def test_csv_valid(self):
        data="time,ecg\n"+"\n".join(f"{i/360},{np.sin(i)}" for i in range(40))
        x,col,meta=parse_ecg_csv(io.BytesIO(data.encode()))
        self.assertEqual(col,"ecg")
        self.assertEqual(len(x),40)
        self.assertAlmostEqual(meta["sampling_rate_hz_inferred"],360,places=3)
    def test_reject_time_only_or_nonfinite(self):
        for data in ("time\n"+"\n".join(map(str,range(20))),
                     "ecg\n"+"\n".join(["0"]*15+["inf"])):
            with self.assertRaises(CSVValidationError):
                parse_ecg_csv(io.BytesIO(data.encode()))
    def test_preprocess(self):
        x=np.sin(np.linspace(0,15,500))
        tensor,_=prepare_for_classifier(x,fs=360,window=187)
        self.assertEqual(tensor.shape,(1,187,1))
        self.assertTrue(np.isfinite(tensor).all())
    def test_procedural_seed(self):
        kwargs=dict(num_samples=400,class_id=0,class_label="N",noise_scale=.03,diversity_seed=42,num_beats=3)
        a,meta=generate_procedural_strip(**kwargs);b,_=generate_procedural_strip(**kwargs)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(len(a),400)
        self.assertTrue(np.isfinite(a).all())
    def test_secrets(self):
        a=Settings(secret_key="change-me-in-production-use-openssl-rand-hex-32")
        b=Settings(secret_key="change-me-in-production-use-openssl-rand-hex-32")
        self.assertNotEqual(a.secret_key,b.secret_key)
        self.assertFalse(a.allow_dev_password_reset_logs)
        self.assertTrue(a.skip_classifier_auto_bootstrap)

class StreamTest(unittest.IsolatedAsyncioTestCase):
    async def test_wrap_and_finish(self):
        sig=np.array([1.,2.,3.])
        loop=stream_signal_chunks(sig,chunk_size=8,tick_ms=10,loop=True)
        self.assertEqual(await anext(loop),[1,2,3,1,2,3,1,2]);await loop.aclose()
        self.assertEqual([x async for x in stream_signal_chunks(sig,chunk_size=2,tick_ms=10,loop=False)],[[1,2],[3]])
    async def test_missing_analysis_is_not_synthesized(self):
        with self.assertRaises(ValueError):
            build_stream_source(stored_csv_path=None,sampling_rate_hz=None,mode="analysis",condition=None)

if __name__=="__main__":unittest.main()
