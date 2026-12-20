# Reconnaissance de gestes (bonjour / oui / non)

## 1. Backend (Python 3.10 ou 3.11 recommandé)
    cd backend
    python -m venv venv && source venv/bin/activate     # Windows : venv\Scripts\activate
    pip install -r requirements.txt

    python 1_collecte.py        # enregistrer les gestes (q pour quitter)
    python 2_entrainement.py    # entraîner le modèle -> models/model.keras
    python 3_temps_reel.py      # tester avec la webcam (OpenCV)
    uvicorn serveur:app --reload --port 8000   # API pour Angular

## 2. Frontend Angular
    #npm i -g @angular/cli
    #ng new frontend --standalone --style=css --routing=false
    cd frontend && ng serve     # http://localhost:4200



ou

cd frontend
npm install
npx ng serve