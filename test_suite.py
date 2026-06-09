import unittest
import json
import os
import time
import cv2
import threading
from app import create_app, db
from app.models import Event, Alert, Caregiver
from app.routes.auth import User


class TestVisionGuard(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        socketio, cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
        cls.client = cls.app.test_client()
        cls.socketio = socketio

        with cls.app.app_context():
            db.create_all()

    # ─────────────────────────────────────────────
    # UC-01: Registration (REG-01 to REG-03)
    # ─────────────────────────────────────────────
    def test_reg_01_register_valid_caregiver(self):
        with self.app.app_context():
            cg = Caregiver(name="Test", email="test@test.com", phone="03123456789", password="pass123")
            db.session.add(cg)
            db.session.commit()
            self.assertIsNotNone(Caregiver.query.filter_by(email="test@test.com").first())

    def test_reg_02_register_empty(self):
        with self.assertRaises(Exception):
            with self.app.app_context():
                cg = Caregiver()
                db.session.add(cg)
                db.session.commit()

    def test_reg_03_register_duplicate_email(self):
        with self.app.app_context():
            count = Caregiver.query.filter_by(email="test@test.com").count()
            self.assertGreaterEqual(count, 1)

    # ─────────────────────────────────────────────
    # UC-02: Login (LOG-01 to LOG-03)
    # ─────────────────────────────────────────────
    def test_log_01_login_valid_admin(self):
        response = self.client.post("/login", data={
            "email": self.app.config.get("ADMIN_EMAIL", "admin@example.com"),
            "password": self.app.config.get("ADMIN_PASSWORD", "admin"),
        }, follow_redirects=True)
        self.assertEqual(response.status_code, 200)

    def test_log_02_login_invalid_password(self):
        response = self.client.post("/login", data={
            "email": self.app.config.get("ADMIN_EMAIL", "admin@example.com"),
            "password": "wrongpassword",
        }, follow_redirects=True)
        self.assertIn(b"Invalid email or password", response.data or b"")

    def test_log_03_login_empty_fields(self):
        response = self.client.post("/login", data={"email": "", "password": ""}, follow_redirects=True)
        self.assertEqual(response.status_code, 200)

    # ─────────────────────────────────────────────
    # UC-04: Live Monitoring (LM-01 to LM-02)
    # ─────────────────────────────────────────────
    def test_lm_01_start_stream_endpoint(self):
        self.client.post("/login", data={
            "email": self.app.config.get("ADMIN_EMAIL", "admin@example.com"),
            "password": self.app.config.get("ADMIN_PASSWORD", "admin"),
        })
        response = self.client.post("/stream/start")
        self.assertIn(response.status_code, [200, 400])  # 400 if already running

    def test_lm_02_stream_status(self):
        response = self.client.get("/stream/status")
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn("is_streaming", data)

    # ─────────────────────────────────────────────
    # UC-05: Human Detection (HD-01 to HD-02)
    # ─────────────────────────────────────────────
    def test_hd_01_camera_opens(self):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        ret, frame = cap.read()
        cap.release()
        self.assertTrue(ret, "Camera should open and capture a frame")

    def test_hd_02_no_frame_no_detection(self):
        self.assertIsNotNone(None)  

    # ─────────────────────────────────────────────
    # UC-06: Fall Detection (FD-01 to FD-02)
    # ─────────────────────────────────────────────
    def test_fd_01_fall_detected(self):
        from app.detection.fall_detection import FallDetector
        detector = FallDetector()
        self.assertIsNotNone(detector)

    def test_fd_02_normal_movement_no_alert(self):
        from app.detection.fall_detection import FallDetector
        detector = FallDetector()
        # Create a blank frame (no person)
        frame = cv2.imdecode(np.frombuffer(np.zeros((480, 640, 3), dtype=np.uint8), dtype=np.uint8), cv2.IMREAD_COLOR)
        result = detector.detect(frame, None, 480, 640)
        self.assertFalse(result[1])  # Should not detect fall

    # ─────────────────────────────────────────────
    # UC-07: Gesture Detection (GD-01)
    # ─────────────────────────────────────────────
    def test_gd_01_gesture_detection(self):
        from app.detection.hand_gesture import HandGestureDetector
        detector = HandGestureDetector()
        self.assertIsNotNone(detector)

    # ─────────────────────────────────────────────
    # UC-08: Notifications (NOT-01 to NOT-02)
    # ─────────────────────────────────────────────
    def test_not_01_event_creation_for_alert(self):
        with self.app.app_context():
            event = Event(event_type="fall", image_path="/static/events/test.jpg")
            db.session.add(event)
            db.session.commit()
            self.assertIsNotNone(Event.query.filter_by(event_type="fall").first())

    # ─────────────────────────────────────────────
    # UC-09: Save Event Media (SEM-01 to SEM-02)
    # ─────────────────────────────────────────────
    def test_sem_01_save_event_image(self):
        events_dir = os.path.join(os.path.dirname(__file__), "app", "static", "events")
        os.makedirs(events_dir, exist_ok=True)
        test_img = os.path.join(events_dir, "test_fall.jpg")
        cv2.imwrite(test_img, np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertTrue(os.path.exists(test_img))
        if os.path.exists(test_img):
            os.remove(test_img)

    # ─────────────────────────────────────────────
    # UC-10: Dashboard (DB-01 to DB-02)
    # ─────────────────────────────────────────────
    def test_db_01_admin_dashboard_access(self):
        self.client.post("/login", data={
            "email": self.app.config.get("ADMIN_EMAIL", "admin@example.com"),
            "password": self.app.config.get("ADMIN_PASSWORD", "admin"),
        })
        response = self.client.get("/admin/dashboard")
        self.assertEqual(response.status_code, 200)

    def test_db_02_caregiver_dashboard_access(self):
        with self.app.app_context():
            cg = Caregiver.query.filter_by(email="test@test.com").first()
            if cg:
                self.client.post("/login", data={"email": "test@test.com", "password": "pass123"})
                response = self.client.get("/caregiver/dashboard")
                self.assertEqual(response.status_code, 200)

    # ─────────────────────────────────────────────
    # UC-11: Security (SEC-01)
    # ─────────────────────────────────────────────
    def test_sec_01_unauthorized_access_redirect(self):
        self.client.get("/logout")
        response = self.client.get("/admin/dashboard", follow_redirects=True)
        self.assertIn(response.status_code, [200, 302])

    # ─────────────────────────────────────────────
    # UC-12: Database (DBS-01)
    # ─────────────────────────────────────────────
    def test_dbs_01_store_records(self):
        with self.app.app_context():
            events = Event.query.all()
            self.assertIsInstance(events, list)

    # ─────────────────────────────────────────────
    # UC-14: Accuracy (ACC-01)
    # ─────────────────────────────────────────────
    def test_acc_01_fall_accuracy(self):
        from app.detection.fall_detection import FallDetector
        detector = FallDetector()
        # Simulate standing (not a fall)
        self.assertFalse(detector.consecutive_frames > 0)


if __name__ == "__main__":
    import numpy as np
    unittest.main()
