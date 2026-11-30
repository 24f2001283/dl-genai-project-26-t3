FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 GRADIO_ANALYTICS_ENABLED=False
WORKDIR /app

RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app.py .
COPY weights/ weights/
# load all three models once at build time, so a wrong weight file fails the build instead of the service
RUN python -c "import app; print('models loaded:', len(app.MODELS))"

EXPOSE 8080
CMD ["python", "app.py"]
