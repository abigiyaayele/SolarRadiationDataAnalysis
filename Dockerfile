# Serves the dashboard from the committed results; no data download needed.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.lock pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -c requirements.lock ".[dashboard]"
COPY configs ./configs
COPY dashboard ./dashboard
COPY reports ./reports
RUN useradd --create-home viewer
USER viewer
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.headless=true"]
