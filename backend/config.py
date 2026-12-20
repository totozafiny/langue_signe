GESTES = ["bonjour", "oui", "non", "neutre"]   # "neutre" = aucun geste
GESTES_AVEC_MAINS = ["bonjour", "oui", "non"]  # gestes où les mains doivent être visibles
SEUIL_MAINS = 0.6      # part minimale d'images avec au moins une main détectée (sinon séquence refusée)
NB_SEQUENCES = 60      # total de séquences par geste
LONGUEUR = 30          # images par séquence
FPS = 15               # cadence commune : collecte, temps réel et API (Angular envoie 15 images/s)
DATA_DIR = "data"
MODEL_PATH = "models/model.keras"
