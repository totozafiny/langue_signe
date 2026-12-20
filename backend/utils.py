import cv2
import numpy as np
import mediapipe as mp
from collections import namedtuple

mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

Resultat = namedtuple("Resultat", "pose_landmarks left_hand_landmarks right_hand_landmarks")

class Detecteur:
    """Pose (corps) + Hands (mains). Le module Hands détecte bien mieux les mains que Holistic.
    Les images doivent être en miroir (cv2.flip) : l'étiquette gauche/droite de MediaPipe
    suppose une vue 'selfie'."""
    def __init__(self):
        self.pose = mp_pose.Pose(model_complexity=0, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.hands = mp_hands.Hands(max_num_hands=2, model_complexity=1,
                                    min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def traiter(self, image_bgr):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        pose = self.pose.process(rgb)
        mains = self.hands.process(rgb)
        gauche = droite = None
        if mains.multi_hand_landmarks:
            for lm, h in zip(mains.multi_hand_landmarks, mains.multi_handedness):
                if h.classification[0].label == "Left":
                    gauche = lm
                else:
                    droite = lm
        return Resultat(pose.pose_landmarks, gauche, droite)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.pose.close(); self.hands.close()

def dessiner(image, res):
    mp_draw.draw_landmarks(image, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    mp_draw.draw_landmarks(image, res.left_hand_landmarks, mp_hands.HAND_CONNECTIONS)
    mp_draw.draw_landmarks(image, res.right_hand_landmarks, mp_hands.HAND_CONNECTIONS)

def keypoints(res):
    """Vecteur de 258 valeurs : pose(33*4) + main gauche(21*3) + main droite(21*3)."""
    pose = (np.array([[p.x, p.y, p.z, p.visibility] for p in res.pose_landmarks.landmark]).flatten()
            if res.pose_landmarks else np.zeros(33 * 4))
    lh = (np.array([[p.x, p.y, p.z] for p in res.left_hand_landmarks.landmark]).flatten()
          if res.left_hand_landmarks else np.zeros(21 * 3))
    rh = (np.array([[p.x, p.y, p.z] for p in res.right_hand_landmarks.landmark]).flatten()
          if res.right_hand_landmarks else np.zeros(21 * 3))
    return np.concatenate([pose, lh, rh])

def normaliser(seq):
    """seq : (T, 258) bruts -> (T, 268) normalisés.
    - haut du corps seulement (points 0 à 24 : visage, épaules, bras, mains ; pas de jambes)
    - positions (x, y) relatives au milieu des épaules, divisées par la largeur d'épaules
    - + variations d'une image à l'autre (le mouvement). Les 134 premières colonnes sont
      les positions, les 134 dernières les variations."""
    seq = np.asarray(seq, dtype=np.float32)
    T = len(seq)
    pose_all = seq[:, :132].reshape(T, 33, 4)[:, :, :2]
    pose = pose_all[:, :25]
    lh = seq[:, 132:195].reshape(T, 21, 3)[:, :, :2]
    rh = seq[:, 195:258].reshape(T, 21, 3)[:, :, :2]

    epaules = (pose_all[:, 11] + pose_all[:, 12]) / 2
    largeur = np.linalg.norm(pose_all[:, 11] - pose_all[:, 12], axis=1)
    largeur = np.where(largeur < 1e-3, 1.0, largeur)

    def norm(pts, main=False):
        out = (pts - epaules[:, None, :]) / largeur[:, None, None]
        if main:   # main non détectée -> reste à 0
            absent = np.all(pts == 0, axis=(1, 2), keepdims=True)
            out = np.where(absent, 0.0, out)
        return out

    pos = np.concatenate([norm(pose).reshape(T, -1),
                          norm(lh, True).reshape(T, -1),
                          norm(rh, True).reshape(T, -1)], axis=1)
    delta = np.diff(pos, axis=0, prepend=pos[:1])
    return np.concatenate([pos, delta], axis=1).astype(np.float32)

def echantillonner(temps, kps, t, longueur, fps):
    """Reconstitue `longueur` images à cadence fixe (fps) se terminant à l'instant t,
    en prenant pour chaque instant cible l'image reçue la plus proche dans le temps.
    Le résultat ne dépend donc plus de la vitesse réelle du navigateur ou du serveur."""
    temps = np.asarray(temps, dtype=np.float64)
    cibles = t - (longueur - 1 - np.arange(longueur)) / fps
    suiv = np.clip(np.searchsorted(temps, cibles), 0, len(temps) - 1)
    prec = np.clip(suiv - 1, 0, len(temps) - 1)
    choix = np.where(np.abs(temps[prec] - cibles) <= np.abs(temps[suiv] - cibles), prec, suiv)
    return np.array([kps[j] for j in choix])
