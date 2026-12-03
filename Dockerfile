FROM python:3.11-slim
ARG INSTALL_ML=false
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt requirements-ml.txt ./
RUN pip install -r requirements.txt && \
    if [ "$INSTALL_ML" = "true" ]; then pip install -r requirements-ml.txt; fi
COPY app ./app
COPY eval ./eval
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
