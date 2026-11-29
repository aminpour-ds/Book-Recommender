# Python image
FROM python:3.12-slim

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

# clean data, train models, evaluate and make charts
CMD ["sh", "-c", "python -m src.data_cleaning && python -m src.train_models && python -m src.wandb_logging_run && python -m src.plot_results"]
