FROM python:3.12-slim
WORKDIR /app
COPY service/requirements.txt service/requirements.txt
RUN pip install --no-cache-dir -r service/requirements.txt
COPY service service
RUN useradd --create-home crew
USER crew
EXPOSE 8000
CMD ["gunicorn", "--chdir", "service", "--workers", "2", "--threads", "2", "--timeout", "60", "--bind", "0.0.0.0:8000", "app:create_app()"]
