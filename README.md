# git remote -v
    origin	https://github.com/totozafiny/langue_signe.git (fetch)
    origin	https://github.com/totozafiny/langue_signe.git (push)
    git add myfile
    git commit -m"creation"
    git push origin main


# Reconnaissance de gestes (bonjour / oui / non)

## 1. Backend (Python 3.10 ou 3.11 recommandé)
    cd backend
    python -m venv venv
    source venv/bin/activate     # Windows : venv\Scripts\activate
    pip install -r requirements.txt

    Voir toutes les dependences installées;
    python -c "import mediapipe, cv2, numpy, tensorflow, keras; print(mediapipe.__version__,cv2.__version__, numpy.__version__, tensorflow.__version__, keras.__version__)"


    python 1_collecte.py        # enregistrer les gestes (q pour quitter)
    python 2_entrainement.py    # entraîner le modèle -> models/model.keras
    python 3_temps_reel.py      # tester avec la webcam (OpenCV)
    

Ce que fait le backend
1. Collecte de données: python 1_collecte.py
2. Voir la qualité de données collectées: python qualite_donnees.py
3. Entraienement : python 2_collecte.py
4. Reconnaissange gestuelle en temps réel: python 3_temps_reel.py

## 2 Avec le frontend angular
    cd frontend-angular
    cd frontend
    npm install
1. Terminal 1 : Lancer le serveur web pour angular
    cd frontend
    npx ng serve
2. Terminal 2: Lancer le serveur api dans backend
    cd backend
    uvicorn serveur:app --reload --port 8000   # API pour Angular

Ouvir un navigateur pour faire un test avec l'adresse: 
http://localhost:4200
