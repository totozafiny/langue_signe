"""Collecte avec contrôle qualité : une séquence où les mains sont trop peu vues est refusée et refaite.
Complète chaque geste jusqu'à NB_SEQUENCES au total. 'q' pour quitter."""
import os, time, cv2, numpy as np
from config import *
from utils import Detecteur, dessiner, keypoints

def texte(frame, t, couleur, y=40):
    cv2.putText(frame, t, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, couleur, 2)

def quitter():
    return cv2.waitKey(1) & 0xFF == ord("q")

cap = cv2.VideoCapture(0)
with Detecteur() as det:
    for geste in GESTES:
        os.makedirs(f"{DATA_DIR}/{geste}", exist_ok=True)
        seq = len(os.listdir(f"{DATA_DIR}/{geste}"))
        while seq < NB_SEQUENCES:
            # --- préparation (les mains s'affichent : placez-vous bien) ---
            debut = time.perf_counter()
            while (reste := 1.5 - (time.perf_counter() - debut)) > 0:
                ok, frame = cap.read()
                if not ok: raise SystemExit("Webcam introuvable")
                frame = cv2.flip(frame, 1)
                dessiner(frame, det.traiter(frame))
                texte(frame, f"{geste.upper()} {seq + 1}/{NB_SEQUENCES} - pret dans {reste:.1f}s", (0, 255, 255))
                cv2.imshow("Collecte", frame)
                if quitter(): raise SystemExit

            # --- enregistrement à cadence fixe (FPS) ---
            donnees, mains_vues = [], 0
            t0 = time.perf_counter()
            for n in range(LONGUEUR):
                while time.perf_counter() < t0 + n / FPS:
                    cap.grab()                      # garde le tampon de la caméra à jour
                ok, frame = cap.read()
                frame = cv2.flip(frame, 1)
                res = det.traiter(frame)
                kp = keypoints(res)
                donnees.append(kp)
                mains_vues += bool(np.any(kp[132:] != 0))
                dessiner(frame, res)
                cv2.rectangle(frame, (0, 0), (int(640 * (n + 1) / LONGUEUR), 8), (0, 255, 0), -1)
                texte(frame, f"GO ! {geste.upper()} - mains : {mains_vues}/{n + 1}", (0, 255, 0))
                cv2.imshow("Collecte", frame)
                if quitter(): raise SystemExit

            ratio = mains_vues / LONGUEUR
            if geste in GESTES_AVEC_MAINS and ratio < SEUIL_MAINS:
                for _ in range(20):               # message de refus (~1 s)
                    ok, frame = cap.read(); frame = cv2.flip(frame, 1)
                    texte(frame, f"REFUSEE : mains vues {ratio:.0%} (min {SEUIL_MAINS:.0%})", (0, 0, 255))
                    texte(frame, "On recommence - montrez bien les mains", (0, 0, 255), 80)
                    cv2.imshow("Collecte", frame); cv2.waitKey(50)
                continue                          # même numéro de séquence : on refait
            np.save(f"{DATA_DIR}/{geste}/{seq}.npy", np.array(donnees))
            seq += 1
cap.release(); cv2.destroyAllWindows()
print("Collecte terminée.")
