import pandas as pd
from pathlib import Path

# 1. Chargement des données nettoyées
df = pd.read_csv("data/processed/cleaned.csv", keep_default_na=False)

# 2. Sélection des colonnes utiles
df = df[["id", "title", "genre", "overview"]].copy()

# 3. Remplacement des virgules par des espaces
df["genre"] = df["genre"].str.replace(",", " ", regex=False)

# 4. Création de la nouvelle feature
df["content"] = df["genre"] + " " + df["overview"]

# 5. Conversion en minuscules
df["content"] = df["content"].str.lower()

# 6. Suppression des espaces inutiles
df["content"] = df["content"].str.replace(r"\s+", " ", regex=True)
df["content"] = df["content"].str.strip()

# 7. Sélection des colonnes finales
df = df[["id", "title", "content"]]

# 8. Vérification
print(df.head())
print(df.shape)
print(df.isnull().sum())
print(df["content"].iloc[0])

# 9. Sauvegarde des features
Path("data/features").mkdir(parents=True, exist_ok=True)

df.to_csv("data/features/features.csv", index=False)

print("Feature Engineering terminé avec succès !")