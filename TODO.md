#### Étape 1 : Structuration et Bonnes Pratiques (Git & Environnement)
*   **Initialiser le projet :** Utilisez un template comme `cookiecutter-data-science` pour structurer vos dossiers (`data/`, `notebooks/`, `src/`, etc.).
*   **Git :** Créez le repo GitHub, ajoutez un `.gitignore` (pour ignorer les données CSV et les modèles lourds). Mettez en place une branche `main` et travaillez sur des branches de features (`feature/preprocessing`, `feature/api`, etc.) avec des Pull Requests.
*   **Environnement :** Créez un fichier `requirements.txt` avec les versions exactes de vos packages (pandas, scikit-learn, xgboost, fastapi, mlflow, etc.).
*   **Linting :** Installez `Ruff`, `Flake8` ou `Black` pour formater votre code proprement.

#### Étape 2 : Modularisation et S3
*   **S3 (Stockage) :** Uploadez votre fichier `creditcard.csv` sur le stockage S3 du SSP Cloud.
*   **Refactoring :** Transformez votre notebook épuré en scripts Python (Modularité) :
    *   `src/data.py` : Pour télécharger les données depuis S3 et faire le Preprocessing.
    *   `src/train.py` : Pour entraîner le modèle XGBoost.

#### Étape 3 : Expérimentation et MLFlow
*   Intégrez **MLflow** dans `train.py`.
*   Faites une procédure d'optimisation (ex: GridSearchCV ou Optuna pour XGBoost) et utilisez MLflow pour "logguer" :
    *   Les hyperparamètres testés (learning_rate, max_depth, scale_pos_weight).
    *   Les métriques métier (PR-AUC, Recall).
    *   Les artefacts (sauvegarder le modèle XGBoost `.pkl` ou `.json` directement dans MLflow).

#### Étape 4 : Création de l'API (FastAPI)
*   Créez un fichier `app/main.py`.
*   Utilisez **FastAPI** pour créer une route `/predict`.
*   L'API doit charger le meilleur modèle sauvegardé lors de l'étape MLflow.
*   Elle doit prendre en entrée un JSON (les 30 variables d'une transaction) et renvoyer `{ "fraud": true/false, "probability": 0.87 }`.

#### Étape 5 : Conteneurisation (Docker)
*   Créez un `Dockerfile` à la racine du projet.
*   Ce fichier doit : partir d'une image Python légère, copier le `requirements.txt`, installer les dépendances, copier le code de l'API et le modèle, et exposer le port (ex: 8000) pour faire tourner FastAPI avec `Uvicorn`.
*   Testez votre image Docker en local.

#### Étape 6 : Déploiement GitOps (ArgoCD sur SSP Cloud)
*   Publiez votre image Docker sur un registre (Docker Hub ou GitHub Container Registry).
*   Créez les fichiers manifestes Kubernetes (`deployment.yaml`, `service.yaml`, `ingress.yaml`) pour déployer votre API.
*   Utilisez **ArgoCD** sur le SSP Cloud : configurez-le pour qu'il "écoute" votre repo GitHub. Dès que vous modifiez le code ou l'image Docker, ArgoCD mettra à jour l'API en production automatiquement.

#### Étape 7 : Documentation et Monitoring
*   **README.md :** Rédigez un super README expliquant comment installer le projet, comment lancer l'API et comment requêter une prédiction. (N'oubliez pas le fichier `LICENSE`).
*   **Monitoring :** Ajoutez des logs basiques dans FastAPI pour garder une trace des prédictions (ex: logging Python classique). Si vous avez le temps, vous pouvez faire un mini-dashboard (Streamlit) qui lit ces logs pour afficher combien de fraudes ont été détectées aujourd'hui.