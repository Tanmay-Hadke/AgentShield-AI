FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY api.py guard.py core.py fallback.py registry.py policy.json demo.html bootstrap_demo.py ./
RUN python bootstrap_demo.py
USER 10001
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000"]
