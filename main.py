import os
import time
import struct
import threading
import queue
import subprocess
import numpy as np
import cv2
import pytesseract
import RPi.GPIO as GPIO
from ultralytics import YOLO
from picamera2 import Picamera2
from gpiozero import Button
from googletrans import Translator

os.environ["AUDIODEV"]        = "hw:0,0"
os.environ["SDL_AUDIODRIVER"] = "alsa"
os.environ["DISPLAY"]         = ""

# ============================================================
#  SETTINGS
# ============================================================
FRAME_WIDTH      = 1280
FRAME_HEIGHT     = 720
CONF_THRESHOLD   = 0.35
DETECTION_DELAY  = 3.5
FAR_DELAY        = 7.0
OCR_DELAY        = 10.0
MODEL_PATH       = "/home/kawther/yolov8n-oiv7_openvino_model"
LANG_BUTTON_PIN  = 17

TRIG_PIN         = 23
ECHO_PIN         = 24
WARN_DISTANCE    = 0.5
MIN_DISTANCE     = 0.02
ECHO_TIMEOUT     = 0.06

DISTANCE_THRESHOLDS = {
    "person": 5000,        "boy": 5000,         "girl": 5000,
    "man": 5000,           "woman": 5000,        "human body": 5000,
    "car": 12000,          "truck": 18000,       "bus": 18000,
    "motorcycle": 6000,    "bicycle": 5000,
    "train": 20000,        "taxi": 12000,        "van": 15000,
    "traffic light": 3000, "stop sign": 3000,
    "traffic sign": 3000,  "parking meter": 2000,
    "chair": 4000,         "table": 6000,        "door": 5000,
    "stairs": 5000,        "couch": 6000,        "ladder": 4000,
    "window": 4000,        "wheelchair": 5000,
    "cat": 3000,           "dog": 3000,          "horse": 8000,
    "bear": 8000,          "elephant": 12000,
}

# ============================================================
#  LANGUAGE
# ============================================================
_lang      = "en"
_lang_lock = threading.Lock()
translator = Translator()
_translation_cache = {}

def get_lang():
    with _lang_lock:
        return _lang

def toggle_language():
    global _lang
    with _lang_lock:
        _lang = "ar" if _lang == "en" else "en"
        new_lang = _lang
    if new_lang == "ar":
        speak("تم التبديل إلى العربية", urgent=True)
    else:
        speak("Switched to English", urgent=True)

def translate_to_arabic(text: str) -> str:
    if text in _translation_cache:
        return _translation_cache[text]
    try:
        result = translator.translate(text, src="en", dest="ar")
        _translation_cache[text] = result.text
        return result.text
    except Exception as e:
        print(f"[TRANSLATE] {e}")
        return text

# ============================================================
#  SPEECH
# ============================================================
_urgent_queue = queue.Queue(maxsize=3)
_normal_queue = queue.Queue(maxsize=5)

def _speech_worker():
    while True:
        text = source = None
        try:
            text   = _urgent_queue.get_nowait()
            source = _urgent_queue
        except queue.Empty:
            try:
                text   = _normal_queue.get_nowait()
                source = _normal_queue
            except queue.Empty:
                time.sleep(0.05)
                continue
        if text is None:
            break
        try:
            lang = "ar" if get_lang() == "ar" else "en"
            proc = subprocess.Popen(
                ["espeak-ng", "-v", lang, "-s", "150", "-a", "200", "--stdout", text],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
            )
            audio, _ = proc.communicate()
            if audio:
                aplay = subprocess.Popen(
                    ["aplay", "-q", "-"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                aplay.communicate(input=audio)
        except Exception as e:
            print(f"[SPEECH] {e}")
        finally:
            source.task_done()

threading.Thread(target=_speech_worker, daemon=True, name="speech_worker").start()

def speak(text: str, urgent: bool = False):
    if not text:
        return
    try:
        (_urgent_queue if urgent else _normal_queue).put_nowait(text)
    except queue.Full:
        pass

def speak_translated(text: str, urgent: bool = False):
    speak(translate_to_arabic(text) if get_lang() == "ar" else text, urgent=urgent)

# ============================================================
#  BEEP
# ============================================================
def _make_beep_wav(freq=1000, duration=0.08, volume=0.8, sample_rate=44100):
    n_samples = int(sample_rate * duration)
    t         = np.linspace(0, duration, n_samples, endpoint=False)
    wave      = (np.sin(2 * np.pi * freq * t) * volume * 32767).astype(np.int16)
    data_size = wave.nbytes
    header = struct.pack(
        '<4sI4s4sIHHIIHH4sI',
        b'RIFF', data_size + 36, b'WAVE',
        b'fmt ', 16, 1, 1,
        sample_rate, sample_rate * 2, 2, 16,
        b'data', data_size
    )
    return header + wave.tobytes()

_BEEP_WAV = _make_beep_wav()

def _play_beep():
    try:
        p = subprocess.Popen(
            ["aplay", "-q", "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        p.communicate(input=_BEEP_WAV)
    except Exception as e:
        print(f"[BEEP] {e}")

# ============================================================
#  ULTRASONIC
# ============================================================
_beep_active   = False
_beep_distance = 1.0
_beep_lock     = threading.Lock()

GPIO.setmode(GPIO.BCM)
GPIO.setup(TRIG_PIN, GPIO.OUT)
GPIO.setup(ECHO_PIN, GPIO.IN)
GPIO.output(TRIG_PIN, False)
time.sleep(0.5)

def _measure_distance():
    GPIO.output(TRIG_PIN, True)
    time.sleep(0.00001)
    GPIO.output(TRIG_PIN, False)

    t = time.time()
    while GPIO.input(ECHO_PIN) == 0:
        if time.time() - t > ECHO_TIMEOUT:
            return None
    start = time.time()

    t = time.time()
    while GPIO.input(ECHO_PIN) == 1:
        if time.time() - t > ECHO_TIMEOUT:
            return None
    end = time.time()

    return (end - start) * 17150 / 100

def _beep_worker():
    while True:
        with _beep_lock:
            active   = _beep_active
            distance = _beep_distance

        if not active:
            time.sleep(0.5)
            continue

        ratio = max(0.0, min(1.0, distance / WARN_DISTANCE))
        delay = 0.08 + ratio * 0.52

        _play_beep()
        time.sleep(delay)

threading.Thread(target=_beep_worker, daemon=True, name="beep_worker").start()

def _ultrasonic_loop():
    global _beep_active, _beep_distance
    readings = []

    while True:
        dist = _measure_distance()

        if dist is None or dist < MIN_DISTANCE or dist > 4.0:
            time.sleep(0.1)
            continue

        readings.append(dist)
        if len(readings) > 10:
            readings.pop(0)

        avg = sum(readings) / len(readings)

        with _beep_lock:
            _beep_distance = avg
            _beep_active   = avg < WARN_DISTANCE

        time.sleep(0.1)

threading.Thread(target=_ultrasonic_loop, daemon=True, name="ultrasonic").start()

# ============================================================
#  OCR
# ============================================================
_last_ocr_said = ""

def _prepare_frame(frame):
    resized  = cv2.resize(frame, None, fx=3.0, fy=3.0,
                          interpolation=cv2.INTER_CUBIC)
    gray     = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    clahe    = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blur     = cv2.GaussianBlur(enhanced, (0, 0), 3)
    sharp    = cv2.addWeighted(enhanced, 1.8, blur, -0.8, 0)
    binary   = cv2.adaptiveThreshold(
        sharp, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 10
    )
    return binary

def get_text(frame):
    global _last_ocr_said
    gray       = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    brightness = np.mean(gray)
    if brightness < 40 or brightness > 230:
        return None

    lang      = get_lang()
    image     = _prepare_frame(frame)
    tess_lang = "ara+eng" if lang == "ar" else "eng"

    try:
        data = pytesseract.image_to_data(
            image,
            config=f"--oem 3 --psm 6 -l {tess_lang}",
            output_type=pytesseract.Output.DICT
        )
    except Exception as e:
        print(f"[OCR] {e}")
        return None

    words = []
    for i in range(len(data["text"])):
        try:
            conf = int(data["conf"][i])
        except (ValueError, TypeError):
            continue
        if conf < 60:
            continue
        word = str(data["text"][i]).strip()
        if len(word) < 2 or sum(c.isalpha() for c in word) < 2:
            continue
        words.append(word)

    if not words:
        return None

    text = " ".join(words[:5])
    if text == _last_ocr_said:
        return None
    _last_ocr_said = text
    return text

# ============================================================
#  BUTTON + YOLO + CAMERA
# ============================================================
lang_button = Button(LANG_BUTTON_PIN, pull_up=True, bounce_time=0.3)
lang_button.when_pressed = lambda: toggle_language()

model = YOLO(MODEL_PATH, task="detect")

picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(
    main={"format": "RGB888", "size": (FRAME_WIDTH, FRAME_HEIGHT)},
    controls={
        "FrameRate":     20,
        "AeEnable":      True,
        "AwbEnable":     True,
        "AfMode":        2,
        "AfSpeed":       1,
        "Sharpness":     2.0,
        "Contrast":      1.2,
        "ExposureValue": 0.5,
    }
))
picam2.start()
time.sleep(3)

speak("System ready. Press button to switch to Arabic.", urgent=True)

# ============================================================
#  OCR THREAD
# ============================================================
_ocr_result      = None
_ocr_running     = False
_ocr_result_lock = threading.Lock()

def _ocr_thread_func(frame):
    global _ocr_running, _ocr_result
    try:
        text = get_text(frame)
        with _ocr_result_lock:
            _ocr_result = text
    finally:
        _ocr_running = False

# ============================================================
#  MAIN LOOP
# ============================================================
last_close_time = last_far_time = last_ocr_time = 0
last_close_msg  = last_far_msg  = ""
frame_count     = 0
results         = None

try:
    while True:
        frame        = picam2.capture_array()
        frame_count += 1
        now          = time.time()

        if frame_count % 8 != 0:
            continue

        results = model.predict(
            source=frame, imgsz=320, device="cpu",
            conf=CONF_THRESHOLD, verbose=False
        )

        close_alerts = []
        far_alerts   = []
        seen_keys    = set()

        for box in results[0].boxes:
            cls_id          = int(box.cls[0])
            label           = model.names[cls_id]
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            x_center        = (x1 + x2) / 2
            area            = (x2 - x1) * (y2 - y1)

            if x_center < FRAME_WIDTH * 0.33:
                direction = "on your left"
            elif x_center > FRAME_WIDTH * 0.66:
                direction = "on your right"
            else:
                direction = "straight ahead"

            key = f"{label}_{direction}"
            if key in seen_keys:
                continue
            seen_keys.add(key)

            alert = f"{label} {direction}"
            if area > DISTANCE_THRESHOLDS.get(label.lower(), 5000):
                close_alerts.append(alert)
            else:
                far_alerts.append(alert)

        if close_alerts and (now - last_close_time > DETECTION_DELAY):
            msg = " and ".join(close_alerts[:2])
            if msg != last_close_msg or (now - last_close_time > DETECTION_DELAY * 2):
                speak_translated(msg, urgent=True)
                last_close_msg  = msg
                last_close_time = now

        if far_alerts and not close_alerts and (now - last_far_time > FAR_DELAY):
            msg = " and ".join(far_alerts[:2])
            if msg != last_far_msg:
                speak_translated(msg, urgent=False)
                last_far_msg  = msg
                last_far_time = now

        if not _ocr_running and not close_alerts and (now - last_ocr_time > OCR_DELAY):
            _ocr_running = True
            threading.Thread(
                target=_ocr_thread_func,
                args=(frame.copy(),),
                daemon=True, name="ocr_thread"
            ).start()
            last_ocr_time = now

        with _ocr_result_lock:
            ocr_text    = _ocr_result
            _ocr_result = None

        if ocr_text:
            if get_lang() == "ar":
                spoken = translate_to_arabic(ocr_text) if ocr_text.isascii() else ocr_text
                speak(f"النص يقول {spoken}", urgent=False)
            else:
                speak(f"Sign reads {ocr_text}", urgent=False)

except KeyboardInterrupt:
    pass

finally:
    try: _urgent_queue.put_nowait(None)
    except queue.Full: pass
    try: picam2.close()
    except Exception: pass
    try: lang_button.close()
    except Exception: pass
    try: GPIO.cleanup()
    except Exception: pass
