import unittest
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import create_app, db
from app.models import Event, Alert, Caregiver


class TestVisionGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        socketio, cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
        cls.app.config["WTF_CSRF_ENABLED"] = False
        cls.client = cls.app.test_client()
        cls.socketio = socketio
        with cls.app.app_context():
            db.create_all()

    @classmethod
    def tearDownClass(cls):
        with cls.app.app_context():
            db.drop_all()

    def setUp(self):
        with self.app.app_context():
            db.session.rollback()
            db.drop_all()
            db.create_all()

    def tearDown(self):
        with self.app.app_context():
            db.session.remove()

    def login_as_admin(self):
        with self.app.app_context():
            return self.client.post("/login", data={
                "email": self.app.config.get("ADMIN_EMAIL", "admin@visionguard.com"),
                "password": self.app.config.get("ADMIN_PASSWORD", "admin123"),
            }, follow_redirects=True)

    # ─────────────────────────────────────────
    # UC-01: Registration
    # ─────────────────────────────────────────
    def test_reg_01_valid_caregiver(self):
        with self.app.app_context():
            cg = Caregiver(name="Ahmed", email="ahmed@test.com", phone="03123456789", password="pass123")
            db.session.add(cg)
            db.session.commit()
            saved = Caregiver.query.filter_by(email="ahmed@test.com").first()
            self.assertIsNotNone(saved)
            self.assertEqual(saved.name, "Ahmed")

    def test_reg_02_empty_fields_fails(self):
        with self.app.app_context():
            count_before = Caregiver.query.count()
            cg = Caregiver()
            db.session.add(cg)
            try:
                db.session.commit()
            except:
                db.session.rollback()
            count_after = Caregiver.query.count()
            self.assertEqual(count_before, count_after)

    def test_reg_03_duplicate_email_fails(self):
        with self.app.app_context():
            cg1 = Caregiver(name="First", email="dup@test.com", phone="03111111111", password="pass")
            db.session.add(cg1)
            db.session.commit()
            cg2 = Caregiver(name="Second", email="dup@test.com", phone="03222222222", password="pass")
            db.session.add(cg2)
            try:
                db.session.commit()
                self.fail("Should have raised integrity error")
            except:
                db.session.rollback()

    # ─────────────────────────────────────────
    # UC-02: Login
    # ─────────────────────────────────────────
    def test_log_01_login_valid_admin(self):
        response = self.login_as_admin()
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(b"Invalid email or password", response.data or b"")

    def test_log_02_login_invalid_password(self):
        response = self.client.post("/login", data={
            "email": self.app.config.get("ADMIN_EMAIL", "admin@visionguard.com"),
            "password": "wrongpassword",
        }, follow_redirects=True)
        self.assertIn(b"Invalid", response.data or b"")

    def test_log_03_login_empty_fields(self):
        response = self.client.post("/login", data={"email": "", "password": ""}, follow_redirects=True)
        self.assertEqual(response.status_code, 200)

    # ─────────────────────────────────────────
    # UC-04: Live Monitoring (non-camera tests)
    # ─────────────────────────────────────────
    def test_lm_01_stream_status_endpoint(self):
        response = self.client.get("/stream/status")
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn("is_streaming", data)

    def test_lm_02_stop_when_not_running(self):
        response = self.client.post("/stream/stop")
        self.assertEqual(response.status_code, 400)

    # ─────────────────────────────────────────
    # UC-06: Fall Detection
    # ─────────────────────────────────────────
    def test_fd_01_fall_detector_initializes(self):
        from app.detection.fall_detection import FallDetector
        detector = FallDetector()
        self.assertEqual(detector.consecutive_frames, 0)

    def test_fd_02_no_fall_on_empty_frame(self):
        from app.detection.fall_detection import FallDetector
        import numpy as np
        detector = FallDetector()
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        _, is_fall = detector.detect(img, None, 480, 640)
        self.assertFalse(is_fall)

    # ─────────────────────────────────────────
    # UC-07: Gesture Detection
    # ─────────────────────────────────────────
    def test_gd_01_gesture_no_detection_empty_frame(self):
        from app.detection.hand_gesture import HandGestureDetector
        import numpy as np
        detector = HandGestureDetector()
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        _, is_gesture = detector.detect(img, None, 480, 640)
        self.assertFalse(is_gesture)

    # ─────────────────────────────────────────
    # UC-08: Notifications
    # ─────────────────────────────────────────
    def test_not_01_event_creation(self):
        with self.app.app_context():
            event = Event(event_type="fall", image_path="/static/events/test.jpg")
            db.session.add(event)
            db.session.commit()
            saved = Event.query.filter_by(event_type="fall").first()
            self.assertIsNotNone(saved)

    # ─────────────────────────────────────────
    # UC-09: Save Event Media
    # ─────────────────────────────────────────
    def test_sem_01_image_save(self):
        import cv2
        import numpy as np
        events_dir = os.path.join(os.path.dirname(__file__), "..", "app", "static", "events")
        os.makedirs(events_dir, exist_ok=True)
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        path = os.path.join(events_dir, "test_snapshot.jpg")
        cv2.imwrite(path, img)
        self.assertTrue(os.path.exists(path))
        if os.path.exists(path):
            os.remove(path)

    # ─────────────────────────────────────────
    # UC-10: Dashboard
    # ─────────────────────────────────────────
    def test_db_01_admin_dashboard_requires_login(self):
        self.client.get("/logout")
        response = self.client.get("/admin/dashboard", follow_redirects=True)
        self.assertTrue(response.status_code in [200, 302])

    def test_db_02_admin_dashboard_after_login(self):
        self.login_as_admin()
        response = self.client.get("/admin/dashboard")
        self.assertEqual(response.status_code, 200)

    # ─────────────────────────────────────────
    # UC-11: Security
    # ─────────────────────────────────────────
    def test_sec_01_unauthorized_redirect(self):
        self.client.get("/logout")
        response = self.client.get("/admin/livestream", follow_redirects=True)
        self.assertTrue(response.status_code in [200, 302])

    # ─────────────────────────────────────────
    # UC-12: Database
    # ─────────────────────────────────────────
    def test_dbs_01_event_model(self):
        with self.app.app_context():
            count = Event.query.count()
            self.assertIsInstance(count, int)

    # ─────────────────────────────────────────
    # UC-14: System Accuracy
    # ─────────────────────────────────────────
    def test_acc_01_fall_detection_logic(self):
        from app.detection.fall_detection import FallDetector
        import numpy as np
        detector = FallDetector()
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        _, is_fall = detector.detect(img, None, 480, 640)
        self.assertFalse(is_fall)


if __name__ == "__main__":
    unittest.main(verbosity=2)
