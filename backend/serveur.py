"""API FastAPI + WebSocket.
Message reçu : 8 octets (horodatage en secondes, float64 big-endian) + image JPEG.
Les images sont rééchantillonnées à FPS images/s selon leur horodatage : la prédiction ne dépend
pas de la vitesse du navigateur ou du serveur.
Lancer : uvicorn serveur:app --port 8000"""
import asyncio, struct, time, cv2, numpy as np
from collections import deque
from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
from config import *
from utils import Detecteur, dessiner, keypoints, normaliser, echantillonner

SEUIL = 0.8

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
model = load_model(MODEL_PATH)

derniere_vue = {"jpeg": None, "t": 0.0, "log": 0.0}   # pour le débogage : ce que le serveur reçoit

@app.get("/vue")
def vue():
    """Dernière image reçue, avec les points détectés (corps et mains) dessinés dessus."""
    if derniere_vue["jpeg"] is None:
        return Response(status_code=204)
    return Response(derniere_vue["jpeg"], media_type="image/jpeg", headers={"Cache-Control": "no-store"})

@app.get("/sante")
def sante():
    return {"ok": True, "gestes": GESTES}

def analyser(frame, t, det, hist):
    """Travail lourd : exécuté dans un thread pour ne pas bloquer le serveur."""
    debut = time.perf_counter()
    res = det.traiter(frame)
    hist.append((t, keypoints(res)))
    if time.perf_counter() - derniere_vue["t"] > 1.0:          # une image annotée par seconde
        annotee = frame.copy(); dessiner(annotee, res)
        ok, buf = cv2.imencode(".jpg", annotee)
        if ok:
            derniere_vue["jpeg"], derniere_vue["t"] = buf.tobytes(), time.perf_counter()
    mains = res.left_hand_landmarks is not None or res.right_hand_landmarks is not None
    duree = (LONGUEUR - 1) / FPS
    info = {"mains": mains, "fps": sum(1 for ti, _ in hist if ti > t - 1.0)}

    ecoule = t - hist[0][0]
    if ecoule < duree * 0.9:   # pas encore assez d'images pour une séquence
        info.update(geste=None, probas={}, progression=min(1.0, ecoule / duree))
    else:
        seq = echantillonner([h[0] for h in hist], [h[1] for h in hist], t, LONGUEUR, FPS)
        p = model(normaliser(seq)[None], training=False).numpy()[0]   # plus rapide que model.predict
        i = int(np.argmax(p))
        info.update(geste=GESTES[i] if p[i] > SEUIL and GESTES[i] != "neutre" else None,
                    probas={g: float(p[k]) for k, g in enumerate(GESTES)}, progression=1.0)
    info["ms"] = round((time.perf_counter() - debut) * 1000)
    if time.perf_counter() - derniere_vue["log"] > 2.0:         # journal dans le terminal, toutes les 2 s
        derniere_vue["log"] = time.perf_counter()
        probas = {g: round(v, 2) for g, v in info.get("probas", {}).items()}
        print(f"image {frame.shape[1]}x{frame.shape[0]} | mains={mains} | {info['fps']} img/s | {info['ms']} ms | {probas}")
    return info

@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    hist = deque(maxlen=120)
    with Detecteur() as det:
        try:
            while True:
                data = await websocket.receive_bytes()
                if len(data) < 9:
                    continue
                t = struct.unpack(">d", data[:8])[0]
                frame = cv2.imdecode(np.frombuffer(data[8:], np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                await websocket.send_json(await asyncio.to_thread(analyser, frame, t, det, hist))
        except (WebSocketDisconnect, RuntimeError):
            pass   # le client a fermé la connexion
