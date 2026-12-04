# Image de l'API de prédiction OPCVM (modèle @production, exporté par src/export_model.py)
# La version de Python DOIT être celle qui a entraîné le modèle (sérialisation cloudpickle).
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# 1) dépendances d'abord : cette couche est mise en cache tant que requirements.txt ne change pas
COPY model_export/requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

# 2) le modèle figé
COPY model_export/ /app/model/

# 3) utilisateur non-root
RUN useradd --create-home --uid 1000 api && chown -R api /app
USER api

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/ping', timeout=3).status==200 else 1)"

CMD ["mlflow", "models", "serve", "-m", "/app/model", "-h", "0.0.0.0", "-p", "8080", "--env-manager", "local"]