import os 
import cv2
import numpy as np
from tensorflow.keras.models import load_model

ROOT_DIR = os.path.abspath(os.path.dirname(__file__)) if "__file__" in globals() else os.getcwd()
PROJECT_FOLDER = os.path.join(ROOT_DIR, "L6 Activity 1")
SRC_FOLDER = os.path.join(PROJECT_FOLDER, "src")
IMAGES_FOLDER = os.path.join(PROJECT_FOLDER, "images")
os.makedirs(SRC_FOLDER, exist_ok=True)
os.makedirs(IMAGES_FOLDER, exist_ok=True)

HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
MODEL_FILENAME = "emotion_model.h5"
MODEL_PATH = os.path.join(SRC_FOLDER, MODEL_FILENAME)

DEFAULT_EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

face_cascade = cv2.CascadeClassifier(HAAR_PATH)
if face_cascade.empty():
    raise RuntimeError("Failed to load Haar Cascade from: " + HAAR_PATH)

model = None
emotion_labels = DEFAULT_EMOTIONS
input_size = (48, 48)
channels = 1

if os.path.exists(MODEL_PATH):
    try:
        model = load_model(MODEL_PATH)
        ishape = model.input_shape
        if len(ishape) == 4:
            _, h, w, c = ishape
            input_size = (h or input_size[0], w or input_size[1])
            channels = c or 1
        elif len(ishape) == 3:
            _, h, w = ishape
            input_size = (h or input_size[0], w or input_size[1])
            channels = 1
        else:
            input_size = (48, 48)
            channels = 1

        out_shape = model.output_shape
        num_classes = out_shape[-1] if out_shape is not None else None
        if isinstance(num_classes, int) and num_classes != len(DEFAULT_EMOTIONS):
            emotion_labels = [f"Emotion_{i}" for i in range(num_classes)]
        else:
            emotion_labels = DEFAULT_EMOTIONS
        print("Loaded emotion model:", MODEL_PATH)
        print("Model input size:", input_size, "channels:", channels)
        print("Emotion labels:", emotion_labels)
    except Exception as e:
        print("Failed to load model:", e)
        model = None
        emotion_labels = DEFAULT_EMOTIONS
else:
    print("Emotion model not found at:", MODEL_PATH)
    print("Continuing with face detection only. Place a Keras model at that path to enable emotion recognition.")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: could not open video capture (camera index 0).")
    exit(1)

FONT = cv2.FONT_HERSHEY_SIMPLEX

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )

        for i, (x, y, w, h) in enumerate(faces):
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

            label = None
            score = None

            if model is not None:
                roi_gray = gray[y:y+h, x:x+w]
                if roi_gray.size == 0:
                    continue
                try:
                    roi = cv2.resize(roi_gray, (input_size[1], input_size[0]))
                except Exception:
                    roi = cv2.resize(roi_gray, (48, 48))

                roi = roi.astype("float32") / 255.0

                if channels == 1:
                    roi = np.expand_dims(roi, -1)
                elif channels == 3:
                    roi = cv2.cvtColor(cv2.cvtColor(roi_gray, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2RGB)
                    roi = cv2.resize(roi, (input_size[1], input_size[0])).astype("float32") / 255.0

                roi = np.expand_dims(roi, 0)

                preds = model.predict(roi)
                if preds is not None:
                    if preds.ndim == 2:
                        probs = preds[0]
                        idx = int(np.argmax(probs))
                        score = float(probs[idx])
                        if idx < len(emotion_labels):
                            label = f"{emotion_labels[idx]}: {score:.2f}"
                        else:
                            label = f"Emotion_{idx}: {score:.2f}"
                    else:
                        label = "Unknown"
                else:
                    label = "No prediction"
            
            if label is None:
                label = f"Face #{i+1}"
            text_size, baseline = cv2.getTextSize(label, FONT, 0.6, 2)
            text_w, text_h = text_size
            text_x = x
            text_y = y - 10 if y - 10 > 10 else y + h + 20 
            cv2.rectangle(frame, (text_x, text_y - text_h - baseline), (text_x + text_w, text_y + 4), (255, 0, 0), cv2.FILLED)
            cv2.putText(frame, label, (text_x, text_y), FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Face + Emotion Detection (press 'q' to quit)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Exited cleanly.")
