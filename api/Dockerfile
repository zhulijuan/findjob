FROM python:3.11-slim
WORKDIR /app

ARG PIP_INDEX_URL=""
COPY api/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir ${PIP_INDEX_URL:+-i $PIP_INDEX_URL} -r requirements.txt

COPY harness/ ./harness/
COPY api/ ./api/
COPY config/ ./config/

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
