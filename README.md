# Real-Time Restricted Object Alert System using YOLO and OpenCV

A real-time computer vision project that uses a pretrained YOLO model to detect restricted objects from a live webcam feed.  
When a restricted object is detected for several consecutive frames, the system triggers a local alert, saves an incident screenshot, and logs the event for human review.

> This project is a proof-of-concept safety monitoring demo. It is not designed to automatically contact emergency services or replace human judgment.



Features
Real-time webcam object detection
Pretrained YOLO model integration
Restricted object filtering
Consecutive-frame detection to reduce false alerts
Local alarm trigger
Alert overlay on video feed
Automatic screenshot capture
CSV incident logging
Manual screenshot option
Tech Stack
Python
OpenCV
Ultralytics YOLO
NumPy
CSV logging
How It Works

The system processes each webcam frame using a pretrained YOLO model.

If a restricted object is detected, a counter increases.
An alert is triggered only when the object appears for multiple consecutive frames.

This helps reduce false alerts caused by unstable one-frame predictions.
Webcam Feed
    ↓
YOLO Detection
    ↓
Restricted Object Check
    ↓
Consecutive Frame Verification
    ↓
Alert + Screenshot + Log
Detected Restricted Objects

By default, the system checks for:

RESTRICTED_CLASSES = {
    "knife",
    "scissors",
    "baseball bat",
}

The project uses a pretrained YOLO model, so detection is limited to the classes supported by that model.

For more advanced detection, a custom-trained YOLO model would be required.

Project Structure
yolo-safety-alert/
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
└── alerts/