
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics.pairwise import cosine_similarity


# 1. Chargement des paramètres
root = Path(__file__).resolve().parents[2]

with open(root / "params.yaml", encoding="utf-8") as f:
    params = yaml.safe_load(f)

k = params["evaluate"]["top_k"]


# 2. Données de référence pour l'évaluation
# ID du film : (films pertinents, films non pertinents)

JUGEMENTS = {
    9355: ({9659, 131631}, {902, 1726, 11120, 14613, 15653, 181808, 241259}),

    8068: (
        {1051, 1428, 8374, 9056, 9367, 10345, 400535},
        {14219, 27582, 40720, 36648}
    ),

 306745: (
    {375785, 17379, 765245, 525183},
    {1049}
),
    1884: ({26505}, {16211, 17630, 32593, 48186, 50357, 50393, 157841, 277217, 352173}),

    535356: ({451955}, {709, 1826, 62156, 256591, 458344, 513576, 515911, 574376, 660000}),

    50725: ({12919, 192132}, {2116, 2752, 8274, 8669, 8923, 11130, 369883, 582913}),

    518452: ({9339, 10067, 21183}, {1592, 10948, 14306, 22660, 28053, 59436, 200713}),

    490448: ({1845, 397517}, {6936, 11077, 13386, 50544, 73937, 84165, 209244, 583268}),

    670428: ({440, 3980, 9035, 11549, 16296}, {29425, 646385}),

    36557: ({886, 9359, 12208, 396371, 585759}, {97, 18501, 41517, 82690}),

    776: ({381341}, {6282, 9427, 12520, 43554, 324668, 356298, 492282, 502074, 694234}),

    2362: ({861, 42425}, {9023, 9886, 19959, 20803, 27205, 77561, 253344, 301875}),

    44945: ({70821, 514619}, {11678, 11846, 15739, 25300, 39210, 50759, 72113, 146233}),

    474764: ({1933, 4552, 10065, 92182, 184345, 253306}, {553, 1951, 169813, 606679}),

    1628: ({409, 433502}, {2897, 3536, 9777, 14698, 378108, 403300, 631060}),

    9573: ({8080, 11081, 323368, 339527, 693113}, {10909, 432836}),

    10060: ({13990}, {3902, 4551, 6575, 13595, 23367, 40720, 318922, 341012, 364111}),

    258509: ({6477, 23398}, {1273, 9671, 9904, 14030, 261470, 520172, 531509, 554596}),

    646385: ({4232, 2367, 35, 512025, 591273, 591275, 632727}, {55846, 104755}),

    11422: ({1251, 3536, 12100}, {9664, 10105, 15244, 72431, 227306, 403300}),

    7227: ({503, 551, 9829, 44918}, {1626, 2133, 5353, 70954, 82657, 818750}),

    242512: ({55779, 407531, 440597, 518158}, {26466, 124470, 138843, 433808, 469916, 554230}),

    419372: ({175116}, {309, 19268, 89673, 195544, 467673, 487476, 513083, 823461}),

    207703: ({668, 3132, 24428, 33624, 56288, 479455}, {15152, 15588, 23479, 337170}),

    2148: ({20156}, {24, 43316, 44716, 109584, 184341, 292011, 352492, 353069}),
}


# 3. Fonction d'évaluation
def evaluer(nom):

    modele = joblib.load(root / params["train"][f"{nom}_model_path"])

    films = modele["movies"].reset_index(drop=True)
    ids = films["id"].to_numpy()
    titres = films["title"].to_numpy()
    X = modele["matrix"]
    n = len(ids)

    if not 1 <= k < n or params["train"]["similarity"] != "cosine":
        raise ValueError("Vérifier les paramètres.")

    # Vérifier les identifiants des films de référence
    positions = {int(film_id): i for i, film_id in enumerate(ids)}

    for film_id in JUGEMENTS:
        if film_id not in positions:
            raise ValueError(f"Film de référence absent du modèle : {film_id}")

    # Calcul des recommandations par lots
    top = np.empty((n, k), dtype=int)

    for debut in range(0, n, 200):

        fin = min(debut + 200, n)

        scores = cosine_similarity(X[debut:fin], X)

        # Exclure le film lui-même
        scores[np.arange(fin - debut), np.arange(debut, fin)] = -np.inf

        top[debut:fin] = scores.argsort(axis=1)[:, ::-1][:, :k]

    # Initialisation des métriques
    total_pertinents = 0
    hits = 0
    details = []

    # Calcul de Precision et Hit Rate
    for film_id, (oui, non) in JUGEMENTS.items():

        i = positions[film_id]
        nb = 0

        for rang, j in enumerate(top[i], 1):

            candidat = int(ids[j])

            if candidat not in oui and candidat not in non:
                # Film non annoté : considéré comme non pertinent
                # pour cette évaluation.
                pass

            pertinent = int(candidat in oui)
            nb += pertinent

            details.append([
                nom, film_id, titres[i],
                rang, candidat, titres[j], pertinent
            ])

        total_pertinents += nb
        hits += int(nb > 0)

    # Calcul des trois métriques
    q = len(JUGEMENTS)
    couverts = int(np.unique(top).size)

    resultats = {
        f"precision_at_{k}": round(total_pertinents / (q * k), 6),
        f"hit_rate_at_{k}": round(hits / q, 6),
        f"coverage_at_{k}": round(couverts / n, 6)
    }

    return resultats, details


# 4. Évaluation des deux modèles
metrics = {}
rapport = []

for nom in ["tfidf", "lsa"]:

    metrics[nom], lignes = evaluer(nom)
    rapport.extend(lignes)

    print(nom.upper())

    for indicateur in ["precision", "hit_rate", "coverage"]:

        valeur = metrics[nom][f"{indicateur}_at_{k}"]
        print(f"{indicateur}@{k} = {valeur:.2%}")


# 5. Sauvegarde des métriques
sortie = root / params["evaluate"]["metrics_path"]

sortie.parent.mkdir(parents=True, exist_ok=True)

with open(sortie, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)


# 6. Sauvegarde des recommandations
colonnes = [
    "model", "query_id", "query_title",
    "rank", "candidate_id", "candidate_title", "relevant"
]

pd.DataFrame(rapport, columns=colonnes).to_csv(
    sortie.with_name("recommendations.csv"),
    index=False,
    encoding="utf-8-sig"
)

print("\nÉvaluation terminée.")
print("Fichiers sauvegardés :")
print(sortie)
print(sortie.with_name("recommendations.csv"))
