FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    MODEL_PATH=./models/best_model.pt

WORKDIR /app

COPY deploy/requirements-ui.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-ui.txt && \
    pip install --no-cache-dir \
        torch==2.15.0 torchvision==0.29.2 \
        --index-url https://download.pytorch.org/whl/cpu

COPY src/ ./src/
COPY deploy/ ./deploy/
COPY checkpoints/mobilenet_v3_small/ckpt_ep10_f1_0.8867.pt ./models/best_model.pt

EXPOSE 8501

CMD ["streamlit", "run", "deploy/app.py", "--server.port=8501", "--server.address=0.0.0.0"]