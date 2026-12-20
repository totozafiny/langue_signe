"""Diagnostic des données collectées : y a-t-il de vrais gestes dans chaque séquence ?"""
import os, numpy as np
from config import *
from utils import normaliser

print(f"{'geste':10} {'n':>4} {'main G':>8} {'main D':>8} {'mouvement':>10} {'tête x':>8} {'tête y':>8}")
suspectes = []
for geste in GESTES:
    lignes = []
    for f in sorted(os.listdir(f"{DATA_DIR}/{geste}")):
        brut = np.load(f"{DATA_DIR}/{geste}/{f}")
        norm = normaliser(brut)
        mg = np.mean(np.any(brut[:, 132:195] != 0, axis=1))   # % d'images avec main gauche vue
        md = np.mean(np.any(brut[:, 195:258] != 0, axis=1))   # % d'images avec main droite vue
        mouv = np.abs(norm[:, 134:]).mean() * 100             # énergie de mouvement
        tx, ty = norm[:, :134][:, 0].std(), norm[:, :134][:, 1].std()   # le nez bouge-t-il ?
        lignes.append((mg, md, mouv, tx, ty))
        if geste == "bonjour" and max(mg, md) < 0.3:
            suspectes.append(f"{geste}/{f}")
    m = np.mean(lignes, axis=0)
    print(f"{geste:10} {len(lignes):>4} {m[0]:>8.0%} {m[1]:>8.0%} {m[2]:>10.2f} {m[3]:>8.3f} {m[4]:>8.3f}")

print("\nLecture : 'main G/D' = part des images où la main est détectée ; 'mouvement' = énergie moyenne ;")
print("'tête x / y' = amplitude des mouvements du nez (x : non, y : oui).")
if suspectes:
    print(f"\n{len(suspectes)} séquences 'bonjour' où aucune main n'est vue plus de 70 % du temps (à supprimer ?) :")
    print(" ".join(suspectes[:30]), "..." if len(suspectes) > 30 else "")
