from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# 1. Chargement des paramètres
root = Path(__file__).resolve().parents[2]

with open(root / "params.yaml", encoding="utf-8") as f:
    params = yaml.safe_load(f)["train"]


# 2. Chargement des données
df = pd.read_csv(
    root / params["input_path"],
    keep_default_na=False
)

if params["similarity"] != "cosine":
    raise ValueError("Ce script utilise uniquement la similarité cosinus.")


# 3. Modèle 1 : TF-IDF
tfidf = TfidfVectorizer(
    max_features=params["max_features"],
    stop_words=params["stop_words"]
)

X_tfidf = tfidf.fit_transform(df["content"])


# 4. Modèle 2 : LSA
svd = TruncatedSVD(
    n_components=params["n_components"],
    random_state=params["random_state"]
)

X_lsa = svd.fit_transform(X_tfidf)


# 5. Sauvegarde des modèles
def sauvegarder(chemin, matrice, svd=None):

    fichier = root / chemin
    fichier.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump({
        "movies": df[["id", "title"]],
        "vectorizer": tfidf,
        "svd": svd,
        "matrix": matrice
    }, fichier)

    print(fichier.name, matrice.shape)


sauvegarder(params["tfidf_model_path"], X_tfidf)
sauvegarder(params["lsa_model_path"], X_lsa, svd)


# 6. Fonction de recommandation
def recommander(movie_id, matrice):

    i = df.index[df["id"] == movie_id][0]

    scores = cosine_similarity(
        matrice[i:i+1], matrice
    )[0]

    # Exclure le film lui-même
    scores[i] = -float("inf")

    # Sélectionner les meilleurs films
    top = scores.argsort()[::-1][:params["top_k"]]

    return df.iloc[top]["title"].tolist()


# 7. Test avec The Godfather
print("TF-IDF :", recommander(238, X_tfidf))
print("LSA :", recommander(238, X_lsa))