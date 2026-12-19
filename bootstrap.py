# Run once: trains version 1 and puts it live
import mlflow
from mlflow import MlflowClient
from sklearn.linear_model import LinearRegression
from config import MODEL_NAME, PROD_ALIAS

traffic = [[250], [300], [350], [400], [450], [500], [550], [600]]
cpu     = [39, 47, 54, 62, 70, 77, 85, 92]

with mlflow.start_run():
    model = LinearRegression().fit(traffic, cpu)
    info = mlflow.sklearn.log_model(model, name="model", registered_model_name=MODEL_NAME)

MlflowClient().set_registered_model_alias(MODEL_NAME, PROD_ALIAS, info.registered_model_version)
print(f"Version {info.registered_model_version} is live")
