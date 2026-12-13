# Python image: same Python version as the local PC (3.14), so the pinned requirements match
FROM python:3.14-slim

# show print output directly in the logs
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# install the libraries
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy the code
COPY src ./src
COPY api ./api
COPY ui ./ui

# clean data, train models, then evaluate + log to W&B (offline).
# wandb_logging_run runs the evaluation, which also saves the reports and charts.
CMD ["sh", "-c", "python -m src.data_cleaning && python -m src.train_models && python -m src.wandb_logging_run"]
