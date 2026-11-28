import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_log_error
import xgboost as xgb

train_df = pd.read_csv("train.csv")

X = train_df.copy()
y = X.pop("hours_spent")
X = X.drop(["log_hours", "hours_bucket", "project_id"],axis=1)

cat_cols = X.select_dtypes(exclude=["number", "bool"]).columns
for col in cat_cols:
    # Check if non-null values are booleans
    non_null_types = set(X[col].dropna().map(type))
    if bool in non_null_types:
        X[col] = X[col].astype("float")  # keeps NaNs as NaN, True->1.0, False->0.0
    else:
        X[col] = X[col].astype("category")

X_train, X_test, y_train, y_test = train_test_split(X, y,  random_state=67)

y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

model = xgb.XGBRegressor(
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=20,
    enable_categorical=True,
    random_state=0,
    n_estimators = 1000,
    learning_rate=0.05
)

model.fit(X_train,y_train_log, eval_set=[(X_test,y_test_log)],verbose=False)

thresholds = model.feature_importances_
thresholds.sort(descending=True)

thres_set = pd.Series(index=thresholds)
for thresh in thresholds:
    selector = SelectFromModel(model,prefit=True,threshold=thresh)
    selector.fit(X_train,y_train)

    selected_cols = selector.get_feature_names_out()

    X_train_sel = X_train[selected_cols]
    X_test_sel = X_test[selected_cols]

    sel_model = xgb.XGBRegressor(
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=20,
    enable_categorical=True,
    random_state=0,
    n_estimators = 1000,
    learning_rate=0.05
)

    sel_model.fit(X_train_sel,y_train_log, eval_set=[(X_test_sel,y_test_log)],verbose=False)
    pred2 = np.expm1(sel_model.predict(X_test_sel)).clip(min=0)

    rmsle = root_mean_squared_log_error(y_test,pred2)
    print("threshold", thresh,"features", selected_cols.size, "rmsle", rmsle)
    thres_set[thresh] = rmsle

selector = SelectFromModel(model,prefit=True,threshold=thres_set.idxmin()) # type: ignore
selector.fit(X_train,y_train)

selected_cols = selector.get_feature_names_out()

X_train_sel = X_train[selected_cols]
X_test_sel = X_test[selected_cols]

model_fin = xgb.XGBRegressor(
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=20,
    enable_categorical=True,
    random_state=0,
    n_estimators = 1000,
    learning_rate=0.05
)

model_fin.fit(X_train_sel,y_train_log, eval_set=[(X_test_sel,y_test_log)],verbose=False)
pred_train = np.expm1(model_fin.predict(X_train_sel)).clip(min=0)
pred_test = np.expm1(model_fin.predict(X_test_sel)).clip(min=0)
print("Train RMSLE", root_mean_squared_log_error(y_train,pred_train), "Test RMSLE", root_mean_squared_log_error(y_test,pred_test))

# Final pred

test_df = pd.read_csv("test.csv")
test_df_index = test_df.pop("project_id")
X = test_df.copy()

cat_cols = X.select_dtypes(exclude=["number", "bool"]).columns
for col in cat_cols:
    # Check if non-null values are booleans
    non_null_types = set(X[col].dropna().map(type))
    if bool in non_null_types:
        X[col] = X[col].astype("float")  # keeps NaNs as NaN, True->1.0, False->0.0
    else:
        X[col] = X[col].astype("category")

X_sel = X[selected_cols]

pred_test = np.expm1(model_fin.predict(X_sel))

predictions = pd.DataFrame(pred_test,index=test_df_index,columns=["hours_spent"])
print(predictions.head())
predictions.to_csv("predictions.csv")