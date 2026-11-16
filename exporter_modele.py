
# ===== 1. Importer les bibliothèques =====
import mlflow
import mlflow.sklearn
import os
import shutil

# ===== 2. Se connecter à la base du Registry (TP4) =====
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# ===== 3. Charger le modèle champion depuis le Registry =====
model_uri = "models:/churn-model@champion"

try:
    model = mlflow.sklearn.load_model(model_uri)
    print("Modèle champion chargé avec succès.")

except Exception as e:
    print(f"Erreur lors du chargement du modèle : {e}")
    raise

# ===== 4. Supprimer l'ancien dossier model s'il existe =====
if os.path.exists("model"):
    shutil.rmtree("model")

# ===== 5. Exporter le modèle dans le dossier model =====
mlflow.sklearn.save_model(
    sk_model=model,
    path="model",
    serialization_format="cloudpickle"
)

print("Champion exporté avec succès dans le dossier model/")
