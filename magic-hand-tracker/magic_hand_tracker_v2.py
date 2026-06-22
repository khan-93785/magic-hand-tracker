import cv2
import mediapipe as mp
import time
import os
import urllib.request
import random
import math
import numpy as np
from datetime import datetime
import threading

# ─── Optional sound support (pygame) ─────────────────────────────────────────
try:
    import pygame
    pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
    SOUND_ENABLED = False
except ImportError:
    SOUND_ENABLED = False
    print("[WARN] pygame not found. Run: pip install pygame   (sounds disabled)")

# ══════════════════════════════════════════════════════════════════════════════
#  PROCEDURAL SOUND GENERATOR  (no audio files needed)
# ══════════════════════════════════════════════════════════════════════════════
def _make_tone(freq=440, duration=0.08, volume=0.35, wave="sine"):
    """Generate a numpy PCM buffer and return a pygame Sound object."""
    if not SOUND_ENABLED:
        return None
    sample_rate = 44100
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    if wave == "sine":
        samples = np.sin(2 * np.pi * freq * t)
    elif wave == "square":
        samples = np.sign(np.sin(2 * np.pi * freq * t))
    elif wave == "saw":
        samples = 2 * (t * freq - np.floor(t * freq + 0.5))
    else:
        samples = np.sin(2 * np.pi * freq * t)
    # Fade out
    fade = np.linspace(1, 0, len(samples))
    samples = (samples * fade * volume * 32767).astype(np.int16)
    if pygame.mixer.get_init() and pygame.mixer.get_init()[2] == 2:
        samples = np.column_stack((samples, samples))
    sound = pygame.sndarray.make_sound(samples)
    return sound

# Pre-build sound palette
if SOUND_ENABLED:
    SOUNDS = {
        "sparkle":   [_make_tone(f, 0.07, 0.25, "sine")   for f in [880, 1047, 1319, 1568]],
        "zap":       [_make_tone(f, 0.06, 0.30, "square") for f in [200, 150, 100]],
        "thumbs_up": _make_tone(523, 0.15, 0.4, "sine"),
        "thumbs_dn": _make_tone(262, 0.20, 0.4, "saw"),
        "peace":     _make_tone(659, 0.12, 0.35, "sine"),
        "fist":      _make_tone(110, 0.18, 0.45, "square"),
        "palm":      _make_tone(392, 0.14, 0.35, "sine"),
        "screenshot":_make_tone(1046, 0.25, 0.5, "sine"),
        "laser":     _make_tone(300, 0.10, 0.30, "saw"),
    }
else:
    SOUNDS = {}

_sound_lock = threading.Lock()
_last_sound_time = {}

def play_sound(name, cooldown=0.3):
    """Play a named sound with per-key cooldown to avoid spam."""
    if not SOUND_ENABLED or name not in SOUNDS:
        return
    now = time.time()
    with _sound_lock:
        if now - _last_sound_time.get(name, 0) < cooldown:
            return
        _last_sound_time[name] = now
    s = SOUNDS[name]
    if isinstance(s, list):
        random.choice(s).play()
    else:
        s.play()

# ══════════════════════════════════════════════════════════════════════════════
#  GESTURE RECOGNISER
# ══════════════════════════════════════════════════════════════════════════════
def finger_states(lms, w, h):
    """Return list of 5 booleans [thumb, index, middle, ring, pinky] = extended."""
    tips  = [4, 8, 12, 16, 20]
    bases = [2, 6, 10, 14, 18]
    ext = []
    # Thumb: compare x (mirrored feed)
    ext.append(lms[tips[0]].x < lms[bases[0]].x)
    # Other fingers: tip y < base y (higher on screen = smaller y)
    for i in range(1, 5):
        ext.append(lms[tips[i]].y < lms[bases[i]].y)
    return ext

def recognise_gesture(lms, w, h):
    """Return gesture label string."""
    ext = finger_states(lms, w, h)
    thumb, index, middle, ring, pinky = ext

    # Open Palm – all five extended
    if all(ext):
        return "OPEN PALM"

    # Fist – none extended
    if not any(ext):
        return "FIST"

    # Thumbs Up – only thumb up
    if thumb and not index and not middle and not ring and not pinky:
        # Thumb tip above wrist
        if lms[4].y < lms[0].y:
            return "THUMBS UP"

    # Thumbs Down – only thumb extended, tip below wrist
    if thumb and not index and not middle and not ring and not pinky:
        if lms[4].y > lms[0].y:
            return "THUMBS DOWN"

    # Peace / V – index + middle only
    if not thumb and index and middle and not ring and not pinky:
        return "PEACE ✌"

    return ""

GESTURE_COLORS = {
    "OPEN PALM":   (0, 220, 255),
    "FIST":        (0, 80, 255),
    "THUMBS UP":   (0, 255, 100),
    "THUMBS DOWN": (0, 60, 200),
    "PEACE ✌":    (200, 0, 255),
}
GESTURE_SOUNDS = {
    "OPEN PALM":   "palm",
    "FIST":        "fist",
    "THUMBS UP":   "thumbs_up",
    "THUMBS DOWN": "thumbs_dn",
    "PEACE ✌":    "peace",
}

# ══════════════════════════════════════════════════════════════════════════════
#  TRAIL MANAGER  (glow trails behind fingertips)
# ══════════════════════════════════════════════════════════════════════════════
class TrailManager:
    def __init__(self, max_len=18):
        self.trails = {}   # key: (hand_idx, tip_id) → deque of (x,y,t)
        self.max_len = max_len

    def update(self, hand_idx, tip_id, x, y):
        key = (hand_idx, tip_id)
        if key not in self.trails:
            self.trails[key] = []
        self.trails[key].append((x, y, time.time()))
        if len(self.trails[key]) > self.max_len:
            self.trails[key].pop(0)

    def draw(self, frame):
        for pts in self.trails.values():
            for i in range(1, len(pts)):
                alpha = i / len(pts)
                thickness = max(1, int(4 * alpha))
                color = (
                    int(50  + 200 * alpha),
                    int(200 * alpha),
                    int(255 * alpha),
                )
                cv2.line(frame, (pts[i-1][0], pts[i-1][1]),
                                (pts[i][0],   pts[i][1]), color, thickness)

    def clear_old(self, max_age=0.4):
        now = time.time()
        for key in list(self.trails.keys()):
            self.trails[key] = [(x, y, t) for x, y, t in self.trails[key]
                                if now - t < max_age]

# ══════════════════════════════════════════════════════════════════════════════
#  HAND ANALYTICS TRACKER
# ══════════════════════════════════════════════════════════════════════════════
class HandAnalytics:
    def __init__(self):
        self.prev_wrist = {}   # hand_idx → (x, y, t)
        self.speed      = {}   # hand_idx → px/s
        self.max_speed  = {}
        self.span_px    = {}   # thumb-to-pinky spread

    def update(self, hand_idx, lms, w, h):
        wx = int(lms[0].x * w)
        wy = int(lms[0].y * h)
        now = time.time()

        if hand_idx in self.prev_wrist:
            px, py, pt = self.prev_wrist[hand_idx]
            dt = now - pt
            if dt > 0:
                dist = math.hypot(wx - px, wy - py)
                spd  = dist / dt
                self.speed[hand_idx] = spd
                self.max_speed[hand_idx] = max(
                    self.max_speed.get(hand_idx, 0), spd)

        self.prev_wrist[hand_idx] = (wx, wy, now)

        # Span: distance thumb tip (4) ↔ pinky tip (20)
        tx = int(lms[4].x * w);  ty = int(lms[4].y * h)
        px2 = int(lms[20].x * w); py2 = int(lms[20].y * h)
        self.span_px[hand_idx] = int(math.hypot(tx - px2, ty - py2))

    def get(self, hand_idx):
        return {
            "speed":     self.speed.get(hand_idx, 0),
            "max_speed": self.max_speed.get(hand_idx, 0),
            "span":      self.span_px.get(hand_idx, 0),
        }

# ══════════════════════════════════════════════════════════════════════════════
#  FIREWORKS  (triggered on two-hand detected)
# ══════════════════════════════════════════════════════════════════════════════
class FireworkSystem:
    def __init__(self):
        self.bursts = []  # list of particles

    def burst(self, x, y, n=30):
        for _ in range(n):
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(2, 8)
            color = (random.randint(100, 255),
                     random.randint(100, 255),
                     random.randint(100, 255))
            self.bursts.append({
                "x": float(x), "y": float(y),
                "vx": math.cos(angle) * speed,
                "vy": math.sin(angle) * speed,
                "life": 1.0, "color": color
            })

    def update_draw(self, frame):
        for p in self.bursts[:]:
            p["x"]    += p["vx"]
            p["y"]    += p["vy"]
            p["vy"]   += 0.15   # gravity
            p["life"] -= 0.03
            if p["life"] <= 0:
                self.bursts.remove(p)
            else:
                r = max(1, int(4 * p["life"]))
                cv2.circle(frame, (int(p["x"]), int(p["y"])), r,
                           p["color"], cv2.FILLED)

# ══════════════════════════════════════════════════════════════════════════════
#  SCREENSHOT HELPER
# ══════════════════════════════════════════════════════════════════════════════
os.makedirs("screenshots", exist_ok=True)
_screenshot_flash = 0   # frames remaining for white flash overlay

def take_screenshot(frame):
    
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = f"screenshots/gesture_{ts}.png"
    cv2.imwrite(path, frame)
    _screenshot_flash = 6
    play_sound("screenshot", cooldown=1.0)
    print(f"[SCREENSHOT] Saved → {path}")

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN – model download
# ══════════════════════════════════════════════════════════════════════════════
model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("--> Downloading Google's Hand Tracking Model...")
    url = ("https://storage.googleapis.com/mediapipe-models/"
           "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
    urllib.request.urlretrieve(url, model_path)

BaseOptions         = mp.tasks.BaseOptions
HandLandmarker      = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode   = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2
)

# ── Camera & recorder ─────────────────────────────────────────────────────────
cap          = cv2.VideoCapture(0)
frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc       = cv2.VideoWriter_fourcc(*'mp4v')
video_saver  = cv2.VideoWriter('my_magic_hand_video.mp4', fourcc, 20.0,
                                (frame_width, frame_height))

connections = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),
    (15,16),(13,17),(17,18),(18,19),(19,20),(0,17)
]
fingertips = [4, 8, 12, 16, 20]

# ── Feature instances ─────────────────────────────────────────────────────────
magic_particles = []
trails          = TrailManager(max_len=20)
analytics       = HandAnalytics()
fireworks       = FireworkSystem()

previous_time       = 0
frame_timestamp_ms  = 0

# Per-gesture screenshot cooldown (seconds)
_gesture_screenshot_cooldown = {}
SCREENSHOT_GESTURES = {"THUMBS UP", "PEACE ✌"}
SCREENSHOT_COOLDOWN = 3.0   # seconds between auto-shots per gesture

# Track last gesture per hand to avoid sound spam
_last_gesture = {}

print("--> Booting up MAGIC VISION ENGINE v2 … Press 'q' to quit & save!")
print("    Auto-screenshot triggers: THUMBS UP, PEACE ✌")
print("    Press 'S' manually for a screenshot anytime.")

# ══════════════════════════════════════════════════════════════════════════════
with HandLandmarker.create_from_options(options) as detector:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame     = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        frame_timestamp_ms += 33
        result = detector.detect_for_video(mp_image, frame_timestamp_ms)

        num_hands_detected = 0
        all_gestures = []

        if result.hand_landmarks:
            num_hands_detected = len(result.hand_landmarks)

            for h_idx, hand_landmarks in enumerate(result.hand_landmarks):
                hand_color = (180, 105, 255) if h_idx == 0 else (100, 255, 100)

                # ── Analytics update ──────────────────────────────────────
                analytics.update(h_idx, hand_landmarks, frame_width, frame_height)
                stats = analytics.get(h_idx)

                # ── Gesture recognition ───────────────────────────────────
                gesture = recognise_gesture(hand_landmarks, frame_width, frame_height)
                all_gestures.append(gesture)

                if gesture:
                    g_color = GESTURE_COLORS.get(gesture, (255, 255, 255))
                    # Sound – only on new gesture
                    if _last_gesture.get(h_idx) != gesture:
                        play_sound(GESTURE_SOUNDS.get(gesture, ""), cooldown=0.5)
                        _last_gesture[h_idx] = gesture

                    # Auto-screenshot on specific gestures
                    if gesture in SCREENSHOT_GESTURES:
                        now = time.time()
                        key = (h_idx, gesture)
                        if now - _gesture_screenshot_cooldown.get(key, 0) > SCREENSHOT_COOLDOWN:
                            _gesture_screenshot_cooldown[key] = now
                            take_screenshot(frame)
                else:
                    _last_gesture[h_idx] = ""

                # ── Skeleton ──────────────────────────────────────────────
                for connection in connections:
                    s = hand_landmarks[connection[0]]
                    e = hand_landmarks[connection[1]]
                    x1, y1 = int(s.x * frame_width),  int(s.y * frame_height)
                    x2, y2 = int(e.x * frame_width),  int(e.y * frame_height)
                    cv2.line(frame, (x1, y1), (x2, y2), hand_color, 2)

                # ── Joints + particles + trails ───────────────────────────
                for lm_id, lm in enumerate(hand_landmarks):
                    cx, cy = int(lm.x * frame_width), int(lm.y * frame_height)
                    cv2.circle(frame, (cx, cy), 4, (255, 255, 0), cv2.FILLED)

                    if lm_id in fingertips:
                        trails.update(h_idx, lm_id, cx, cy)

                        if random.random() > 0.4:
                            magic_particles.append({
                                "x": float(cx), "y": float(cy),
                                "vx": random.uniform(-2.0, 2.0),
                                "vy": random.uniform(-4.0, -1.0),
                                "life": 1.0,
                                "color": (
                                    random.randint(150, 255),
                                    random.randint(200, 255),
                                    255,
                                )
                            })
                        # Sparkle sound on fast finger movement
                        if stats["speed"] > 300 and random.random() > 0.85:
                            play_sound("sparkle", cooldown=0.12)

                # ── Speed colour-glow ring on wrist ───────────────────────
                wx = int(hand_landmarks[0].x * frame_width)
                wy = int(hand_landmarks[0].y * frame_height)
                spd_norm  = min(stats["speed"] / 800.0, 1.0)
                ring_color = (
                    int(255 * spd_norm),
                    int(255 * (1 - spd_norm)),
                    100,
                )
                cv2.circle(frame, (wx, wy), 12, ring_color, 2)

                # ── Per-hand analytics badge ───────────────────────────────
                bx = 10 if h_idx == 0 else frame_width - 210
                by = frame_height - 120
                cv2.rectangle(frame, (bx, by), (bx + 200, by + 110),
                              (30, 30, 30), cv2.FILLED)
                cv2.rectangle(frame, (bx, by), (bx + 200, by + 110),
                              hand_color, 1)
                label = "Hand 1" if h_idx == 0 else "Hand 2"
                cv2.putText(frame, label,
                            (bx + 8, by + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, hand_color, 1)
                cv2.putText(frame,
                            f"Speed : {int(stats['speed'])} px/s",
                            (bx + 8, by + 42),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                cv2.putText(frame,
                            f"Max Spd: {int(stats['max_speed'])} px/s",
                            (bx + 8, by + 62),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
                cv2.putText(frame,
                            f"Span   : {stats['span']} px",
                            (bx + 8, by + 82),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
                if gesture:
                    g_color = GESTURE_COLORS.get(gesture, (255, 255, 255))
                    cv2.putText(frame, gesture,
                                (bx + 8, by + 102),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, g_color, 1)

            # ── Two-hand: laser beams + fireworks ─────────────────────────
            if num_hands_detected == 2:
                h1 = result.hand_landmarks[0]
                h2 = result.hand_landmarks[1]
                laser_colors = [
                    (255, 80,  80),
                    (80,  255, 255),
                    (80,  255, 80),
                    (255, 80,  255),
                    (0,   200, 255),
                ]
                for i, tip_id in enumerate(fingertips):
                    x1, y1 = int(h1[tip_id].x * frame_width),  int(h1[tip_id].y * frame_height)
                    x2, y2 = int(h2[tip_id].x * frame_width),  int(h2[tip_id].y * frame_height)
                    cv2.line(frame, (x1, y1), (x2, y2), laser_colors[i], 3)
                    cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)

                play_sound("laser", cooldown=0.5)

                # Occasional firework burst between palm centres
                if random.random() > 0.97:
                    mx = (int(h1[0].x * frame_width) + int(h2[0].x * frame_width)) // 2
                    my = (int(h1[0].y * frame_height) + int(h2[0].y * frame_height)) // 2
                    fireworks.burst(mx, my, n=25)

        # ── Trails ────────────────────────────────────────────────────────────
        trails.clear_old()
        trails.draw(frame)

        # ── Magic particles ────────────────────────────────────────────────────
        for particle in magic_particles[:]:
            particle["x"]    += particle["vx"]
            particle["y"]    += particle["vy"]
            particle["life"] -= 0.04
            if particle["life"] <= 0:
                magic_particles.remove(particle)
            else:
                px, py = int(particle["x"]), int(particle["y"])
                pr = max(1, int(6 * particle["life"]))
                cv2.circle(frame, (px, py), pr, particle["color"], cv2.FILLED)

        # ── Fireworks ─────────────────────────────────────────────────────────
        fireworks.update_draw(frame)

        # ── Screenshot flash overlay ───────────────────────────────────────────
        
        if _screenshot_flash > 0:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (frame_width, frame_height),
                          (255, 255, 255), cv2.FILLED)
            alpha = _screenshot_flash / 6.0 * 0.55
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            _screenshot_flash -= 1

        # ── HUD ───────────────────────────────────────────────────────────────
        current_time = time.time()
        fps = 1 / (current_time - previous_time) if (current_time - previous_time) > 0 else 0
        previous_time = current_time

        cv2.rectangle(frame, (15, 15), (270, 145), (35, 35, 35), cv2.FILLED)
        cv2.rectangle(frame, (15, 15), (270, 145), (100, 100, 100), 1)

        cv2.putText(frame, f"Hands Detected: {num_hands_detected}",
                    (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"FPS: {int(fps)}",
                    (25, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(frame, f"Particles: {len(magic_particles)}",
                    (25, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)

        # Active gestures summary
        active = [g for g in all_gestures if g]
        g_str  = " | ".join(active) if active else "—"
        cv2.putText(frame, f"Gesture: {g_str}",
                    (25, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 100, 255), 1)
        cv2.putText(frame, "S=Screenshot  Q=Quit",
                    (25, 127), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)

        # REC dot
        cv2.circle(frame, (28, 140), 5, (0, 0, 255), cv2.FILLED)
        cv2.putText(frame, "SAVING TO MP4",
                    (43, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)

        # ── Write & display ───────────────────────────────────────────────────
        video_saver.write(frame)
        cv2.imshow("Sci-Fi Magic Hand Tracker  v2", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("--> Wrapping up your movie file...")
            break
        elif key == ord('s') or key == ord('S'):
            take_screenshot(frame)

cap.release()
video_saver.release()
cv2.destroyAllWindows()
print("--> Done!  Video saved as 'my_magic_hand_video.mp4'")
print(f"    Screenshots saved in  'screenshots/'  folder")
