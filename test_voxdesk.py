"""Run with python -m unittest -v. Speech tests need setup_voice.py first."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4
import wave

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import server


class DemoTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        database = patch.object(server, "DB", Path(temp.name) / "test.sqlite3")
        database.start()
        self.addCleanup(database.stop)
        self.client = TestClient(server.app)
        self.addCleanup(self.client.close)
        self.session = str(uuid4())

    def ask(self, message):
        response = self.client.post("/api/chat", json={"session": self.session, "message": message})
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_confirm_and_isolate(self):
        self.assertEqual(self.ask("track my order")["step"], "Need order ID")
        self.assertIn("today", self.ask("four eight two one")["text"])
        self.assertEqual(self.ask("reschedule it")["step"], "Need day")
        self.assertEqual(self.ask("Friday")["step"], "Confirm change")
        self.assertEqual(self.ask("Yes, please.")["intent"], "confirmed")
        self.assertIn("friday", self.ask("Where is it?")["text"])
        self.session = str(uuid4())
        self.assertIn("today", self.ask("4821")["text"])

    def test_cancel(self):
        self.assertEqual(self.ask("Reschedule 4,821 for Friday")["step"], "Confirm change")
        self.assertEqual(self.ask("No")["intent"], "cancel")
        self.ask("yes")
        self.assertIn("today", self.ask("track it")["text"])

    def test_unknown_order(self):
        self.ask("track 7352")
        self.assertIsNone(self.ask("reschedule 0000 for Monday")["order"])
        self.assertEqual(self.ask("yes")["step"], "Need order ID")
        self.assertIn("tomorrow", self.ask("track 7352")["text"])

    def test_drawings(self):
        strokes = {
            4: [[(88,14),(28,89),(118,89)],[(88,20),(88,131)]],
            8: [[(75,68),(48,49),(45,26),(61,15),(84,16),(100,32),(90,52),
                 (48,87),(40,104),(53,122),(78,127),(97,117),(100,94),(75,68)]],
            2: [[(30,45),(40,26),(63,16),(89,19),(107,35),(107,55),(31,124),(113,124)]],
            1: [[(72,16),(72,127)]],
        }
        for expected, paths in strokes.items():
            with self.subTest(digit=expected):
                canvas = Image.new("L", (144,144))
                for path in paths:
                    ImageDraw.Draw(canvas).line(path, fill=255, width=15, joint="curve")
                r = self.client.post("/api/digit", json={"pixels": list(canvas.tobytes())})
                self.assertEqual(r.json()["digit"], expected)

    def test_blank_pad(self):
        r = self.client.post("/api/digit", json={"pixels": [0]*(144**2)})
        self.assertEqual(r.status_code, 422)

    @unittest.skipUnless((server.SPEECH / "model.bin").exists(), "Whisper weights missing")
    def test_sample(self):
        clip = (server.ROOT / "static" / "sample.wav").read_bytes()
        r = self.client.post("/api/transcribe", files={"audio": ("voice.wav", clip)})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.ask(r.json()["text"])["intent"], "track")

    @unittest.skipUnless((server.SPEECH / "model.bin").exists(), "Whisper weights missing")
    def test_silence(self):
        clip = io.BytesIO()
        with wave.open(clip, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, 'NONE', 'NONE'))
            wav.writeframes(bytes(32000))
        r = self.client.post("/api/transcribe", files={"audio": ("silent.wav", clip.getvalue())})
        self.assertEqual(r.status_code, 422)
        self.assertIn("No speech", r.json()["detail"])
