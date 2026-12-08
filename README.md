# KinéIA — Évaluation intelligente du geste en rééducation physique

Projet développé dans le cadre d'une démarche orientée **Data Science, Computer Vision et santé / rééducation**, visant à accompagner l'exécution des exercices de kinésithérapie grâce à l'analyse posturale en temps réel.

## Contexte et objectif

Lors d'une rééducation à domicile ou en suivi, il est souvent difficile de savoir si un mouvement est exécuté avec la bonne posture sans la présence constante d'un praticien — et un mauvais positionnement peut limiter l'efficacité de l'exercice ou provoquer des compensations indésirables.

**KinéIA** propose un prototype d'assistant qui :
* Détecte la posture corporelle à partir d'un flux vidéo ou d'une caméra via **YOLOv8-pose** et **OpenCV**.
* Évalue la qualité du mouvement selon une approche **hybride** combinant :
  * un modèle d'apprentissage (**TensorFlow / Keras**) entraîné sur des données de mouvement (dont le jeu de données **KiMoRe**),
  * des **règles biomécaniques** (angles articulaires, visibilité des articulations clés, contrôle d'une seule personne détectée) pour éviter les faux scores lorsqu'un membre n'est pas visible.
* Fournit un retour immédiat afin d'aider l'utilisateur à ajuster sa posture.

## Ce que démontre ce projet

* **Intégration IA + règles métier :** combinaison d'un modèle ML/DL avec des contraintes biomécaniques explicites pour fiabiliser l'évaluation en conditions réelles.
* **Pipeline de bout en bout :** préparation des données et entraînement (`ml/`), modèles/normalisation (`models/`), API et logique d'analyse (`backend/` avec **FastAPI**), et interface web (`static/`).
* **Rigueur d'ingénierie :** gestion des cas limites (occlusions, multi-personnes, absence de score plutôt qu'une estimation trompeuse) et structuration claire du dépôt.

## Aperçu de l'architecture

* `backend/` : serveur **FastAPI** et moteur d'analyse posturale (`pose_analyzer.py`, `main.py`).
* `ml/` : scripts de traitement et d'entraînement liés à la classification des gestes.
* `models/` : poids de modèles et paramètres associés.
* `static/` : interface front-end légère pour interagir avec l'application.
* `requirements.txt` : liste des bibliothèques nécessaires pour reproduire l'environnement.

## Interface web
<img width="1587" height="931" alt="image" src="https://github.com/user-attachments/assets/2ca5c4df-65cb-4372-94fb-e63c9787bb2e" />
<img width="1563" height="903" alt="image" src="https://github.com/user-attachments/assets/50322fc6-0cb0-44ea-a2b3-8b4edcffb1f2" />

## Démarrage rapide

```bash
git clone [https://github.com/Mariama-Bawa/kine_ia_app.git](https://github.com/Mariama-Bawa/kine_ia_app.git)
cd kine_ia_app
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn backend.main:app --reload

<img width="1587" height="931" alt="image" src="https://github.com/user-attachments/assets/2ca5c4df-65cb-4372-94fb-e63c9787bb2e" />
<img width="1563" height="903" alt="image" src="https://github.com/user-attachments/assets/898ff620-32de-43d9-984a-2cf1c964104c" />


