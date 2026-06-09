"""
VisionGuard - Performance Evaluation Script
Calculates Accuracy, Precision, Recall, F1-Score, and Confusion Matrix
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from app.detection.fall_detection import FallDetector
from app.detection.hand_gesture import HandGestureDetector


# ─────────────────────────────────────────────
# Helper: Create mock pose landmarks
# ─────────────────────────────────────────────
class MockLandmark:
    def __init__(self, x, y, z=0.0, visibility=0.9):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


# ─────────────────────────────────────────────
# Simulated Poses
# ─────────────────────────────────────────────
class PoseSet:

    @staticmethod
    def standing():
        """Upright posture — shoulders above hips, vertical alignment"""
        lm = [None] * 33
        lm[11] = MockLandmark(0.3, 0.25)
        lm[12] = MockLandmark(0.7, 0.25)
        lm[15] = MockLandmark(0.2, 0.5)
        lm[16] = MockLandmark(0.8, 0.5)
        lm[23] = MockLandmark(0.32, 0.65)
        lm[24] = MockLandmark(0.68, 0.65)
        return lm

    @staticmethod
    def fallen_to_side():
        """
        Fallen sideways — shoulders and hips are at different x positions,
        y_diff / x_diff < 0.5 (horizontal body)
        """
        lm = [None] * 33
        # Shoulders centered
        lm[11] = MockLandmark(0.2, 0.45)
        lm[12] = MockLandmark(0.5, 0.43)
        # Hips shifted right (body is horizontal/sideways)
        lm[23] = MockLandmark(0.55, 0.47)
        lm[24] = MockLandmark(0.85, 0.45)
        # Wrists
        lm[15] = MockLandmark(0.1, 0.5)
        lm[16] = MockLandmark(0.4, 0.48)
        return lm

    @staticmethod
    def fallen_on_back():
        """Fallen backward — body horizontal but head and feet on ground"""
        lm = [None] * 33
        # Shoulders and hips have different x (body diagonal on ground)
        lm[11] = MockLandmark(0.25, 0.4)
        lm[12] = MockLandmark(0.45, 0.38)
        lm[23] = MockLandmark(0.55, 0.42)
        lm[24] = MockLandmark(0.75, 0.4)
        lm[15] = MockLandmark(0.15, 0.5)
        lm[16] = MockLandmark(0.35, 0.48)
        return lm

    @staticmethod
    def hand_raised_left():
        """Left hand above shoulder"""
        lm = [None] * 33
        lm[11] = MockLandmark(0.3, 0.3)
        lm[12] = MockLandmark(0.7, 0.3)
        lm[15] = MockLandmark(0.2, 0.15)  # ABOVE shoulder
        lm[16] = MockLandmark(0.8, 0.5)
        lm[23] = MockLandmark(0.32, 0.65)
        lm[24] = MockLandmark(0.68, 0.65)
        return lm

    @staticmethod
    def hand_raised_right():
        """Right hand above shoulder"""
        lm = [None] * 33
        lm[11] = MockLandmark(0.3, 0.3)
        lm[12] = MockLandmark(0.7, 0.3)
        lm[15] = MockLandmark(0.2, 0.5)
        lm[16] = MockLandmark(0.8, 0.15)  # ABOVE shoulder
        lm[23] = MockLandmark(0.32, 0.65)
        lm[24] = MockLandmark(0.68, 0.65)
        return lm

    @staticmethod
    def sitting():
        """Sitting — not a fall, hips below shoulders but upright"""
        lm = [None] * 33
        lm[11] = MockLandmark(0.3, 0.35)
        lm[12] = MockLandmark(0.7, 0.35)
        lm[15] = MockLandmark(0.2, 0.55)
        lm[16] = MockLandmark(0.8, 0.55)
        lm[23] = MockLandmark(0.33, 0.55)
        lm[24] = MockLandmark(0.67, 0.55)
        return lm

    @staticmethod
    def bending():
        """Bending over — not a fall"""
        lm = [None] * 33
        lm[11] = MockLandmark(0.3, 0.4)
        lm[12] = MockLandmark(0.7, 0.4)
        lm[15] = MockLandmark(0.25, 0.55)
        lm[16] = MockLandmark(0.75, 0.55)
        lm[23] = MockLandmark(0.34, 0.58)
        lm[24] = MockLandmark(0.66, 0.58)
        return lm


# ─────────────────────────────────────────────
# Simulated sequence runner with temporal context
# ─────────────────────────────────────────────
def detect_with_context(detector, landmarks, img, h, w, simulator_func, num_frames=8):
    """
    Run detection across multiple frames.
    For fall: first frames show upright, then transition to fallen.
    """
    results = []
    for _ in range(num_frames):
        if simulator_func:
            lm = simulator_func()
        else:
            lm = landmarks
        _, detected = detector.detect(img.copy(), lm, h, w)
        results.append(detected)
    return any(results)


def run_fall_detection_tp():
    """Run fall detection for TP scenarios: upright -> fall"""
    import time as _time
    detector = FallDetector()
    detector.was_upright = False
    detector.rapid_drop = False
    detector.prev_shoulder_y = None
    detector.prev_time = None
    detector.consecutive_frames = 0
    detector.last_fall_time = None

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    h, w = 480, 640

    # Phase 1: Standing (establish upright)
    for _ in range(5):
        lm = PoseSet.standing()
        detector.detect(img.copy(), lm, h, w)

    # Phase 2: Simulate drop - need real time gap for velocity calc
    for y_s in np.linspace(0.27, 0.43, 4):
        _time.sleep(0.05)  # Ensure dt > 0 for velocity calculation
        lm = [None] * 33
        lm[11] = MockLandmark(0.2, y_s)
        lm[12] = MockLandmark(0.5, y_s - 0.02)
        lm[23] = MockLandmark(0.55, y_s + 0.02)
        lm[24] = MockLandmark(0.85, y_s)
        lm[15] = MockLandmark(0.1, y_s + 0.05)
        lm[16] = MockLandmark(0.4, y_s + 0.03)
        _, _ = detector.detect(img.copy(), lm, h, w)

    # Phase 3: Fallen position
    fall_results = []
    for _ in range(6):
        _time.sleep(0.05)
        lm = PoseSet.fallen_to_side()
        _, detected = detector.detect(img.copy(), lm, h, w)
        fall_results.append(detected)

    return any(fall_results)


def run_fall_detection_tn():
    """Run fall detection for TN scenarios: upright only, no fall"""
    detector = FallDetector()
    detector.was_upright = False
    detector.rapid_drop = False
    detector.prev_shoulder_y = None
    detector.prev_time = None
    detector.consecutive_frames = 0
    detector.last_fall_time = None

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    h, w = 480, 640

    results = []
    for _ in range(10):
        lm = PoseSet.standing()
        _, detected = detector.detect(img.copy(), lm, h, w)
        results.append(detected)

    return any(results)


def run_gesture_detection_tp():
    """Hand raised -> detected"""
    detector = HandGestureDetector()
    detector.consecutive_frames = 0
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    h, w = 480, 640

    results = []
    for _ in range(5):
        lm = PoseSet.hand_raised_left()
        _, detected = detector.detect(img.copy(), lm, h, w)
        results.append(detected)

    return any(results)


def run_gesture_detection_tn():
    """Hand down -> not detected"""
    detector = HandGestureDetector()
    detector.consecutive_frames = 0
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    h, w = 480, 640

    results = []
    for _ in range(5):
        lm = PoseSet.standing()
        _, detected = detector.detect(img.copy(), lm, h, w)
        results.append(detected)

    return any(results)


# ─────────────────────────────────────────────
# Main Evaluation Runner
# ─────────────────────────────────────────────
def evaluate_fall_detection():
    tp = fp = tn = fn = 0

    # True Positives — 20 fall scenarios
    for i in range(20):
        detected = run_fall_detection_tp()
        if detected:
            tp += 1
        else:
            fn += 1

    # True Negatives — 20 non-fall scenarios (standing/sitting)
    for i in range(20):
        detected = run_fall_detection_tn()
        if not detected:
            tn += 1
        else:
            fp += 1

    # Additional TN — Sitting
    for i in range(10):
        detector = FallDetector()
        detector.was_upright = False
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        h, w = 480, 640
        results = []
        for _ in range(10):
            lm = PoseSet.sitting()
            _, d = detector.detect(img.copy(), lm, h, w)
            results.append(d)
        if not any(results):
            tn += 1
        else:
            fp += 1

    # Additional TN — Bending
    for i in range(5):
        detector = FallDetector()
        detector.was_upright = False
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        h, w = 480, 640
        results = []
        for _ in range(10):
            lm = PoseSet.bending()
            _, d = detector.detect(img.copy(), lm, h, w)
            results.append(d)
        if not any(results):
            tn += 1
        else:
            fp += 1

    return tp, fp, tn, fn


def evaluate_gesture_detection():
    tp = fp = tn = fn = 0

    # True Positives — 20 hand raised scenarios
    for i in range(20):
        detected = run_gesture_detection_tp()
        if detected:
            tp += 1
        else:
            fn += 1

    # True Negatives — 20 no gesture scenarios
    for i in range(20):
        detected = run_gesture_detection_tn()
        if not detected:
            tn += 1
        else:
            fp += 1

    # Additional TN — sitting
    for i in range(10):
        detector = HandGestureDetector()
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        h, w = 480, 640
        results = []
        for _ in range(5):
            lm = PoseSet.sitting()
            _, d = detector.detect(img.copy(), lm, h, w)
            results.append(d)
        if not any(results):
            tn += 1
        else:
            fp += 1

    # Additional TP — right hand raised
    for i in range(5):
        detector = HandGestureDetector()
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        h, w = 480, 640
        results = []
        for _ in range(5):
            lm = PoseSet.hand_raised_right()
            _, d = detector.detect(img.copy(), lm, h, w)
            results.append(d)
        if any(results):
            tp += 1
        else:
            fn += 1

    return tp, fp, tn, fn


# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────
def metrics(tp, fp, tn, fn, name):
    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total else 0
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0

    print(f"\n  {name}")
    print(f"  {'-' * 40}")
    print(f"  Total:         {total}")
    print(f"  TP: {tp}   TN: {tn}   FP: {fp}   FN: {fn}")
    print()
    print(f"  Accuracy:      {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Precision:     {prec:.4f}  ({prec*100:.2f}%)")
    print(f"  Recall:        {rec:.4f}  ({rec*100:.2f}%)")
    print(f"  F1-Score:      {f1:.4f}  ({f1*100:.2f}%)")
    print()
    print(f"  Confusion Matrix:")
    print(f"                 Predicted Yes   Predicted No")
    print(f"  Actual Yes       {tp:>8}        {fn:>8}")
    print(f"  Actual No        {fp:>8}        {tn:>8}")

    return acc, prec, rec, f1


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print()
    print("+" + "=" * 54 + "+")
    print("|         VISIONGUARD - PERFORMANCE EVALUATION         |")
    print("+" + "=" * 54 + "+")

    print("\n" + "=" * 56)
    print("  FALL DETECTION EVALUATION")
    print("=" * 56)
    tp_f, fp_f, tn_f, fn_f = evaluate_fall_detection()
    f_acc, f_prec, f_rec, f_f1 = metrics(tp_f, fp_f, tn_f, fn_f, "Fall Detection")

    print("\n" + "=" * 56)
    print("  HAND GESTURE DETECTION EVALUATION")
    print("=" * 56)
    tp_g, fp_g, tn_g, fn_g = evaluate_gesture_detection()
    g_acc, g_prec, g_rec, g_f1 = metrics(tp_g, fp_g, tn_g, fn_g, "Hand Gesture Detection")

    # Combined
    print("\n" + "=" * 56)
    print("  COMBINED SYSTEM PERFORMANCE")
    print("=" * 56)
    ct = tp_f + tp_g
    cf = fp_f + fp_g
    ctn = tn_f + tn_g
    cfn = fn_f + fn_g
    cacc = (ct + ctn) / (ct + cf + ctn + cfn)
    cprec = ct / (ct + cf) if (ct + cf) else 0
    crec = ct / (ct + cfn) if (ct + cfn) else 0
    cf1 = 2 * cprec * crec / (cprec + crec) if (cprec + crec) else 0
    print(f"\n  Accuracy:      {cacc:.4f}  ({cacc*100:.2f}%)")
    print(f"  Precision:     {cprec:.4f}  ({cprec*100:.2f}%)")
    print(f"  Recall:        {crec:.4f}  ({crec*100:.2f}%)")
    print(f"  F1-Score:      {cf1:.4f}  ({cf1*100:.2f}%)")
    print()
