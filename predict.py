import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_log_error

train_df = pd.read_csv("train.csv")

X = train_df.copy()
y = X.pop("hours_spent")
X = X.drop(["log_hours", "hours_bucket", "project_id"],axis=1)

Xd = X.copy()

cat_cols = Xd.select_dtypes(exclude=["float", "int", "bool"]).columns
Xd[cat_cols] = Xd[cat_cols].astype("str").astype("category")



X_train, X_test, y_train, y_test = train_test_split(Xd, y,  random_state=67)

y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

idiot_model = xgb.XGBRegressor(
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=20,
    enable_categorical=True,
    random_state=0,
    n_estimators = 1000,
    learning_rate=0.05
)

idiot_model.fit(X_train,y_train_log, eval_set=[(X_test,y_test_log)])

pred1 = np.expm1(idiot_model.predict(X_test)).clip(min=0)


print("idiot_model", root_mean_squared_log_error(y_test,pred1))