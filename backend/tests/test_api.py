"""API integration checks use a temporary SQLite database and synthetic inputs only."""
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

HAS_RUNTIME = all(importlib.util.find_spec(x) is not None for x in ("sqlalchemy","jose","passlib","email_validator"))

@unittest.skipUnless(HAS_RUNTIME,"Install backend requirements to exercise API")
class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.envkeys=["DATABASE_URL","UPLOADS_DIR","SKIP_CLASSIFIER_AUTO_BOOTSTRAP","ENABLE_MOCK_INFERENCE","ECG_CLASSIFIER_MODEL_PATH"]
        cls.old={k:os.environ.get(k) for k in cls.envkeys}
        os.environ.update(DATABASE_URL="sqlite:///"+str(Path(cls.tmp.name)/"test.db"),
                          UPLOADS_DIR=str(Path(cls.tmp.name)/"uploads"),
                          SKIP_CLASSIFIER_AUTO_BOOTSTRAP="true",ENABLE_MOCK_INFERENCE="false",
                          ECG_CLASSIFIER_MODEL_PATH=str(Path(cls.tmp.name)/"missing.h5"))
        from app.config import get_settings
        get_settings.cache_clear()
        from app.main import app
        cls.client=TestClient(app)
        cls.client.__enter__()
    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None,None,None)
        for k,v in cls.old.items():
            if v is None:os.environ.pop(k,None)
            else:os.environ[k]=v
        from app.config import get_settings
        get_settings.cache_clear()
        cls.tmp.cleanup()
    def test_full_demo_api(self):
        self.assertEqual(self.client.get("/health").status_code,200)
        signup=self.client.post("/api/auth/signup",json={"email":"demo@example.com","password":"local-test-password","full_name":"Demo"})
        self.assertEqual(signup.status_code,200,signup.text)
        auth={"Authorization":"Bearer "+signup.json()["access_token"]}
        self.assertEqual(self.client.get("/api/auth/me",headers=auth).status_code,200)
        token=signup.json()["access_token"]
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/ws/ecg-stream/1"):
                pass
        # Explicit synthetic demo is not a stored analysis and does not require model weights.
        with self.client.websocket_connect("/api/ecg/live",params={"token":token,"mode":"synthetic_demo","loop":False}) as ws:
            self.assertEqual(ws.receive_json()["source"],"procedural_demo")
            self.assertTrue(ws.receive_json()["chunk"])
        data="ecg\n"+"\n".join(str(i%7) for i in range(300))
        resp=self.client.post("/api/ecg/upload",files={"file":("demo.csv",data,"text/csv")},headers=auth)
        self.assertEqual(resp.status_code,503,resp.text)
        self.assertEqual(self.client.get("/api/ecg/history",headers=auth).json(),[])
        self.assertFalse((Path(self.tmp.name)/"uploads").exists())

        # Create a tiny synthetic recording to exercise owner-only access.
        from app.database import SessionLocal
        from app.models import User,ECGUpload,ECGAnalysis
        recording=Path(self.tmp.name)/"recording.csv"
        recording.write_text(data)
        with SessionLocal() as db:
            owner=db.query(User).filter_by(email="demo@example.com").one()
            upload=ECGUpload(user_id=owner.id,filename=recording.name,stored_path=str(recording),file_size=recording.stat().st_size)
            db.add(upload);db.flush()
            analysis=ECGAnalysis(upload_id=upload.id,user_id=owner.id,sampling_rate_hz=360)
            db.add(analysis);db.commit();analysis_id=analysis.id
        second=self.client.post("/api/auth/signup",json={"email":"other@example.com","password":"local-test-password","full_name":"Other"})
        self.assertEqual(second.status_code,200)
        other_token=second.json()["access_token"]
        with self.client.websocket_connect(f"/ws/ecg-stream/{analysis_id}",params={"token":other_token}) as ws:
            self.assertEqual(ws.receive_json()["type"],"error")
        with self.client.websocket_connect("/api/ecg/live",params={"token":token,"mode":"analysis","analysis_id":analysis_id,"loop":False}) as ws:
            self.assertEqual(ws.receive_json()["source"],"analysis_csv")
            self.assertTrue(ws.receive_json()["chunk"])

if __name__=="__main__":unittest.main()
