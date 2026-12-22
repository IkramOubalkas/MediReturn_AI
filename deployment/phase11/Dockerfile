FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY inference.py service.py client.py ./
COPY bundle ./bundle
RUN chmod -R a+rX /app
USER 10001:10001
EXPOSE 8000
CMD ["python","-m","uvicorn","service:create_app","--factory","--host","0.0.0.0","--port","8000","--ssl-keyfile","/run/medireturn/key.pem","--ssl-certfile","/run/medireturn/cert.pem","--no-access-log"]
