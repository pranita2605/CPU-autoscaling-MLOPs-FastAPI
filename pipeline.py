# Nightly retraining pipeline. Usage: python pipeline.py data/night1.csv
import csv
import sys
import mlflow
from mlflow import MlflowClient
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from config import MODEL_NAME, PROD_ALIAS, EXAM_TRAFFIC, EXAM_CPU, GATE_TOLERANCE

client = MlflowClient()


def send_alert(message):
    # In real life: Slack, email or PagerDuty
    print("ALERT to engineers:", message)


def live_version():
    return client.get_model_version_by_alias(MODEL_NAME, PROD_ALIAS).version


def read_data(path):
    traffic, cpu = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            traffic.append([float(row["traffic"])])
            cpu.append(float(row["cpu"]))
    return traffic, cpu


def nightly_pipeline(traffic, cpu):
    # Station 1: raw check. Any impossible reading means stop and alert.
    bad_rows = [c for c in cpu if not (0 < c <= 100)]
    if len(bad_rows) > 0:
        print("Station 1: found", len(bad_rows), "bad rows")
        send_alert(f"{len(bad_rows)} impossible CPU readings. Check the monitoring agent.")
        print(f"HOLD: no retrain tonight, version {live_version()} stays live")
        return
    print("Station 1: data looks clean")

    # Station 2: train
    new_model = LinearRegression()
    new_model.fit(traffic, cpu)
    print("Station 2: new model trained")

    # Station 3: quality gate on the trusted exam
    current  = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{PROD_ALIAS}")
    new_miss = mean_absolute_error(EXAM_CPU, new_model.predict(EXAM_TRAFFIC))
    cur_miss = mean_absolute_error(EXAM_CPU, current.predict(EXAM_TRAFFIC))
    print(f"Station 3: current miss {cur_miss:.1f}, new miss {new_miss:.1f}")

    # Station 4: register and promote only if it passed
    if new_miss <= cur_miss + GATE_TOLERANCE:
        with mlflow.start_run():
            mlflow.log_metric("exam_miss", new_miss)
            info = mlflow.sklearn.log_model(new_model, name="model",
                                            registered_model_name=MODEL_NAME)
        version = info.registered_model_version
        client.set_registered_model_alias(MODEL_NAME, PROD_ALIAS, version)
        print(f"Station 4: PASS, version {version} is now live")
    else:
        print("Station 4: FAIL")
        send_alert(f"New model missed by {new_miss:.1f} on the exam. Data may be wrong.")
        print(f"HOLD: version {live_version()} stays live")


if __name__ == "__main__":
    traffic, cpu = read_data(sys.argv[1])
    nightly_pipeline(traffic, cpu)
