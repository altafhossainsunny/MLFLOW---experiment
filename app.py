from inspect import signature
import os,sys
import mlflow
import numpy as np
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, ElasticNet, Ridge, Lasso
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from joblib import dump, load

from urllib.parse import urlparse
from mlflow.models import infer_signature
import mlflow.sklearn
import logging
from sklearn.datasets import load_wine


logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)

def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)

    # Load the wine dataset as a DataFrame
    wine = load_wine(as_frame=True)
    data = wine.frame
    # Add a dummy 'quality' column for demonstration (since wine dataset does not have 'quality')
    # You may want to use a different target column or dataset
    if 'quality' not in data.columns:
        data['quality'] = np.random.randint(3, 10, size=len(data))
    # Validate DataFrame
    print("Data head:")
    print(data.head())
    # Split the data into training and test sets. (0.75, 0.25) split.
    try:
        train, test = train_test_split(data)
    except Exception as e:
        logger.error(f"Error splitting data: {e}")
        sys.exit(1)

    # The predicted column is "quality" which is a scalar from [3, 9]
    train_x = train.drop(["quality"], axis=1)
    test_x = test.drop(["quality"], axis=1)
    train_y = train[["quality"]]
    test_y = test[["quality"]]

    alpha = float(sys.argv[1] if len(sys.argv)> 1 else 0.5)
    l1_ratio = float(sys.argv[2] if len(sys.argv)> 2 else 0.5)

    with mlflow.start_run():
        lr  = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
        lr.fit(train_x, train_y)

        predicted_qualities = lr.predict(test_x)
        (rmse, mae, r2) = eval_metrics(test_y, predicted_qualities)

        print("ElasticNet model (alpha=%f, l1_ratio=%f):" % (alpha, l1_ratio))
        print("  RMSE: %s" % rmse)
        print("  MAE: %s" % mae)
        print("  R2: %s" % r2)
        mlflow.log_param("alpha", alpha)
        mlflow.log_param("l1_ratio", l1_ratio)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        signature = infer_signature(train_x, lr.predict(train_x))
        tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme

        import datetime
        model_dir = f"model_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        if tracking_url_type_store != "file":
            mlflow.sklearn.log_model(lr, model_dir, signature=signature)
        else:
            mlflow.sklearn.save_model(lr, model_dir, signature=signature)