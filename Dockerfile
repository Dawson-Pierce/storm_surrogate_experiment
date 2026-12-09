FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY lightning.py weather.py fetch_weather.py ./
COPY data/fitted.npz data/fitted.npz
ENTRYPOINT ["python", "fetch_weather.py"]
CMD ["2025-08-22T12"]
