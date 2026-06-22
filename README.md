# ✨ Magic Hand Tracker

**A real-time, sci-fi-inspired computer vision experience.**

Magic Hand Tracker is an interactive Python application that uses MediaPipe and OpenCV to track hand movements in real-time. It goes beyond simple skeleton tracking by turning your hands into interactive controllers—complete with procedural audio, glowing fingertip trails, magic particles, and gesture-triggered fireworks. 

## 🎥 Demo Video


https://github.com/user-attachments/assets/322a406b-3d0b-4338-bccb-3296c8f7bed0


---

## 🚀 Features

* **Real-Time Hand Tracking:** Detects and draws skeletal frameworks for up to two hands simultaneously with high frame rates.
* **Gesture Recognition:** Instantly recognizes specific hand poses:
    * ✋ **Open Palm**
    * ✊ **Fist**
    * 👍 **Thumbs Up** / 👎 **Thumbs Down**
    * ✌️ **Peace Sign**
* **Sci-Fi Visual Effects:** * Glowing, fading trails follow your fingertips.
    * Sparkle particle systems trigger on fast hand movements.
    * Laser beams connect matching fingers when two hands are detected.
    * Fireworks bursts activate between your palms in two-hand mode.
* **Live Analytics HUD:** Displays an on-screen dashboard tracking hand speed (px/s), max speed, and thumb-to-pinky span. Includes a dynamically colored "speed ring" around your wrist.
* **Procedural Audio System:** Generates synthesizer sound effects (sine, square, saw waves) on the fly using Pygame—no external audio files required!
* **Built-In Utilities:** Automatically takes a screenshot when you perform a Thumbs Up or Peace sign, and saves your entire session to an MP4 video file.

---

## 🛠️ Prerequisites

To run this project, you will need **Python 3.8 or higher** and a functional webcam. 

### Required Libraries
```bash
pip install opencv-python mediapipe pygame numpy
