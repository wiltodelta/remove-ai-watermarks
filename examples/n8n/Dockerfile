FROM python:3.13-slim
WORKDIR /app
RUN pip install --no-cache-dir 'remove-ai-watermarks[visible]==0.94.6' flask==3.1.3 gunicorn==27.0.1
COPY app.py .
USER 65534
CMD ["gunicorn", "--no-control-socket", "--bind", "0.0.0.0:8000", "--timeout", "120", "--access-logfile", "-", "app:app"]
