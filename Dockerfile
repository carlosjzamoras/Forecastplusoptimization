# The app only. Training stays outside, so LightGBM and MLflow aren't in the image, and
# neither are the M5 data and the API key: deploy/start.py fetches those when the app starts.
FROM python:3.13-slim

WORKDIR /app
COPY requirements-app.txt deploy/requirements-aws.txt ./
RUN pip install --no-cache-dir --no-compile -r requirements-app.txt -r requirements-aws.txt

COPY .streamlit .streamlit
COPY app.py deploy/start.py ./
COPY src src

RUN useradd app && mkdir data && chown app data
USER app
ENV PYTHONUNBUFFERED=1
EXPOSE 8501
CMD ["python", "start.py"]
