# Image de déploiement de l'application
FROM python:3.11-slim

WORKDIR /app

# Dépendances
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Code : on copie le package src/ (modèle) et le dossier app/
COPY src/ ./src/
COPY app/ ./app/

EXPOSE 8501

# Lancement du tableau de bord
CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.port=8501", "--server.address=0.0.0.0"]
