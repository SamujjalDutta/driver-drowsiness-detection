# Driver Drowsiness Detection System

## Overview
A real-time Driver Drowsiness Detection system built using Python, OpenCV, and MediaPipe.  
The system detects prolonged eye closure using Eye Aspect Ratio (EAR) computed from facial landmarks and triggers an alarm when drowsiness is detected.

This project demonstrates practical implementation of computer vision concepts for real-world safety applications.

---

## Features
- Real-time webcam-based face and eye monitoring
- Eye Aspect Ratio (EAR) computation using facial landmarks
- Consecutive frame-based drowsiness detection logic
- Automatic alarm triggering system
- Live status display (Focused / DROWSY)
- Bounding box visualization using OpenCV

---

## Tech Stack
- **Python 3.11**
- **OpenCV**
- **MediaPipe**
- **NumPy**

---

## How It Works
1. Face landmarks are detected using MediaPipe Face Mesh.
2. Eye landmarks are extracted from the detected facial mesh.
3. Eye Aspect Ratio (EAR) is calculated using vertical and horizontal eye distances.
4. If EAR remains below a predefined threshold for consecutive frames:
   - The system classifies the user as drowsy.
   - An alarm is triggered.
   - Status changes to "DROWSY" on screen.

---

##  Setup & Installation

### 1. Install Dependencies
```bash
pip install -r requirements.txt

## 2. Create and Activate Virtual Environment
        py -3.11 -m venv drowsy_env
        drowsy_env\Scripts\activate

### 3. Run the Application
        python drowsiness.py