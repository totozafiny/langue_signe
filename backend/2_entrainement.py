"""Entraînement : validation croisée (estimation fiable) puis modèle final sur toutes les données."""
import os, json, numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix
from tensorflow.keras import Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from config import *
from utils import normaliser

EPOCHS = 40
rng = np.random.default_rng(0)

X, y = [], []
for i, geste in enumerate(GESTES):
    for f in os.listdir(f"{DATA_DIR}/{geste}"):
        X.append(normaliser(np.load(f"{DATA_DIR}/{geste}/{f}"))); y.append(i)
X = np.array(X); y = np.array(y)
print("Données :", X.shape, "| par geste :", {g: int((y == i).sum()) for i, g in enumerate(GESTES)})
D = X.shape[2] // 2   # première moitié : positions, seconde moitié : mouvements

def decaler(s, dec):
    if dec > 0:  return np.concatenate([np.repeat(s[:1], dec, 0), s[:-dec]])
    if dec < 0:  return np.concatenate([s[-dec:], np.repeat(s[-1:], -dec, 0)])
    return s

def augmenter(Xs, ys, copies=6):
    """Décalage temporel (le geste ne commence jamais exactement au même moment),
    petite variation d'amplitude et bruit adapté à chaque type de canal."""
    bruit = np.concatenate([np.full(D, 0.02), np.full(D, 0.004)]).astype(np.float32)
    sorties, labels = [Xs], [ys]
    for _ in range(copies):
        out = np.stack([decaler(s, int(rng.integers(-6, 7))) * rng.uniform(0.9, 1.1) for s in Xs])
        out = out + rng.normal(0, 1, out.shape).astype(np.float32) * bruit
        sorties.append(out.astype(np.float32)); labels.append(ys)
    return np.concatenate(sorties), np.concatenate(labels)

def construire():
    m = Sequential([
        Input(shape=(LONGUEUR, X.shape[2])),
        LSTM(32),
        Dropout(0.5),
        Dense(32, activation="relu"),
        Dropout(0.5),
        Dense(len(GESTES), activation="softmax"),
    ])
    m.compile(optimizer=Adam(1e-3, clipnorm=1.0), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

# ---- 1) validation croisée 5 plis : une estimation bien plus fiable qu'un test de 53 séquences
print("\n== Validation croisée (5 plis) ==")
scores, vrais, predits = [], [], []
for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y), 1):
    Xa, ya = augmenter(X[tr], y[tr])
    m = construire()
    m.fit(Xa, ya, epochs=EPOCHS, batch_size=32, verbose=0)
    p = m.predict(X[te], verbose=0).argmax(1)
    scores.append((p == y[te]).mean()); vrais += list(y[te]); predits += list(p)
    print(f"pli {k} : précision {scores[-1]:.0%}")
print(f"\nPrécision moyenne : {np.mean(scores):.0%} (± {np.std(scores):.0%})")
print("Matrice de confusion (lignes = vrai geste, colonnes = prédit), ordre :", GESTES)
print(confusion_matrix(vrais, predits))

# ---- 2) modèle final sur toutes les données
print("\n== Modèle final ==")
Xa, ya = augmenter(X, y)
model = construire()
model.fit(Xa, ya, epochs=EPOCHS, batch_size=32, verbose=2)
model.save(MODEL_PATH)
json.dump(GESTES, open("models/labels.json", "w"))
print("Modèle enregistré :", MODEL_PATH)
