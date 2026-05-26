import cv2
import os
import csv
import time
import platform
import threading
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO


MODEL_NAME = "yolo11n.pt"   
CAMERA_INDEX = 0            

CONFIDENCE_THRESHOLD = 0.55
CONSECUTIVE_FRAMES_REQUIRED = 10
ALERT_COOLDOWN_SECONDS = 5

RESTRICTED_CLASSES = {
    "knife",
    "scissors",
    "baseball bat",
}

ALERTS_DIR = Path("alerts")
LOG_FILE = ALERTS_DIR / "incident_log.csv"



# SETUP

ALERTS_DIR.mkdir(exist_ok=True)

if not LOG_FILE.exists():
    with open(LOG_FILE, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "timestamp",
            "detected_class",
            "confidence",
            "screenshot_path"
        ])


def play_alarm():
    """
    Simple local alarm.
    On Windows, it uses winsound.
    On Mac/Linux, it prints terminal beeps.
    """
    system_name = platform.system()

    if system_name == "Windows":
        import winsound
        for _ in range(3):
            winsound.Beep(1200, 300)
            time.sleep(0.1)
    else:
        for _ in range(3):
            print("\a", end="", flush=True)
            time.sleep(0.3)


def save_incident(frame, detected_class, confidence):
    """
    Save screenshot and log detection info.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    safe_class_name = detected_class.replace(" ", "_")
    screenshot_name = f"alert_{timestamp}_{safe_class_name}.jpg"
    screenshot_path = ALERTS_DIR / screenshot_name

    cv2.imwrite(str(screenshot_path), frame)

    with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            timestamp,
            detected_class,
            round(confidence, 3),
            str(screenshot_path)
        ])

    print(f"[ALERT SAVED] {detected_class} | Confidence: {confidence:.2f}")
    print(f"Screenshot: {screenshot_path}")


def draw_alert_overlay(frame, alert_text):
    """
    Draw warning message on the camera frame.
    """
    height, width, _ = frame.shape

    cv2.rectangle(frame, (0, 0), (width, 85), (0, 0, 255), -1)
    cv2.putText(
        frame,
        alert_text,
        (20, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (255, 255, 255),
        3
    )


def draw_info_panel(frame, consecutive_detections):
    """
    Draw small info panel at bottom of frame.
    """
    h, w, _ = frame.shape

    panel_text = (
        f"Restricted detection frames: "
        f"{consecutive_detections}/{CONSECUTIVE_FRAMES_REQUIRED}"
    )

    cv2.rectangle(frame, (0, h - 55), (w, h), (30, 30, 30), -1)
    cv2.putText(
        frame,
        panel_text,
        (20, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


def main():
    print("=" * 60)
    print("Real-Time Restricted Object Alert System")
    print("=" * 60)
    print("Loading YOLO model...")

    try:
        model = YOLO(MODEL_NAME)
    except Exception as e:
        print("Could not load model.")
        print("Try changing MODEL_NAME from 'yolo11n.pt' to 'yolov8n.pt'.")
        print("Error:", e)
        return

    print("Opening webcam...")
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        print("Try changing CAMERA_INDEX from 0 to 1 in main.py.")
        return

    consecutive_detections = 0
    last_alert_time = 0

    print("System started successfully.")
    print("Controls:")
    print("  q = quit")
    print("  s = save manual screenshot")
    print("=" * 60)

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Error: Could not read frame from webcam.")
            break

        # YOLO prediction on current frame
        results = model.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            verbose=False
        )

        result = results[0]
        annotated_frame = result.plot()

        restricted_detected = False
        highest_confidence = 0.0
        detected_class_name = ""

        # Check detections
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = model.names[class_id]

                if class_name in RESTRICTED_CLASSES:
                    restricted_detected = True

                    if confidence > highest_confidence:
                        highest_confidence = confidence
                        detected_class_name = class_name

        # Consecutive frame logic
        if restricted_detected:
            consecutive_detections += 1
        else:
            consecutive_detections = 0

        draw_info_panel(annotated_frame, consecutive_detections)

        # Trigger alert only after enough consecutive detections
        current_time = time.time()

        if consecutive_detections >= CONSECUTIVE_FRAMES_REQUIRED:
            draw_alert_overlay(
                annotated_frame,
                f"ALERT: {detected_class_name.upper()} DETECTED"
            )

            if current_time - last_alert_time >= ALERT_COOLDOWN_SECONDS:
                last_alert_time = current_time

                save_incident(
                    frame=annotated_frame,
                    detected_class=detected_class_name,
                    confidence=highest_confidence
                )

                alarm_thread = threading.Thread(target=play_alarm)
                alarm_thread.daemon = True
                alarm_thread.start()
        annotated_frame = cv2.resize(annotated_frame, (1500, 800))
        cv2.imshow("YOLO Real-Time Safety Alert System", annotated_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            print("Closing system...")
            break

        if key == ord("s"):
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            manual_path = ALERTS_DIR / f"manual_screenshot_{timestamp}.jpg"
            cv2.imwrite(str(manual_path), annotated_frame)
            print(f"Manual screenshot saved: {manual_path}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
