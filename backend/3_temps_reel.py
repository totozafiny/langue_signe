"""Reconnaissance en temps réel avec la webcam (OpenCV)."""
import time, cv2, numpy as np
from collections import deque
from tensorflow.keras.models import load_model
from config import *
from utils import Detecteur, dessiner, keypoints, normaliser

model = load_model(MODEL_PATH)
buffer = deque(maxlen=LONGUEUR)
SEUIL = 0.8
cap = cv2.VideoCapture(0)
affiche, dernier = "", 0.0
with Detecteur() as det:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok: break
        frame = cv2.flip(frame, 1)
        res = det.traiter(frame)
        dessiner(frame, res)
        maintenant = time.perf_counter()
        if maintenant - dernier >= 1 / FPS:          # même cadence qu'à la collecte
            dernier = maintenant
            buffer.append(keypoints(res))
            if len(buffer) == LONGUEUR:
                p = model.predict(np.expand_dims(normaliser(np.array(buffer)), 0), verbose=0)[0]
                i = int(np.argmax(p))
                affiche = f"{GESTES[i]} ({p[i]:.0%})" if p[i] > SEUIL and GESTES[i] != "neutre" else ""
        cv2.rectangle(frame, (0, 0), (640, 50), (30, 30, 30), -1)
        cv2.putText(frame, affiche, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
        mains = res.left_hand_landmarks is not None or res.right_hand_landmarks is not None
        cv2.putText(frame, "mains OK" if mains else "mains ?", (500, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if mains else (0, 0, 255), 2)
        cv2.imshow("Reconnaissance", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
cap.release(); cv2.destroyAllWindows()
