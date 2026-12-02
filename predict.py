import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb

# print(plt.style.available)
# plt.style.use("seaborn-v0_8-whitegrid")
df = pd.read_csv("train.csv")

print("init done")



# %%
X = df.copy()
y = X.pop("hours_spent")
X = X.drop(["log_hours", "hours_bucket", "project_id"],axis=1)
X.head()

# %%
X["pct_active_days"] = X.active_commit_days / X.project_span_days.replace(0, np.nan)
X["commits_per_day"] = X.num_commits / X.project_span_days.replace(0, np.nan)
X["commits_per_active_dat"] = X.num_commits / X.active_commit_days.replace(0, np.nan)

# %%
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_log_error

cat_cols = X.select_dtypes(exclude=["number", "bool"]).columns
for col in cat_cols:
    # Check if non-null values are booleans
    non_null_types = set(X[col].dropna().map(type))
    if bool in non_null_types:
        X[col] = X[col].astype("bool")  # keeps NaNs as NaN, True->1.0, False->0.0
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
    learning_rate=0.03
)

model.fit(X_train,y_train_log, eval_set=[(X_test,y_test_log)],verbose=False)

pred1 = np.expm1(model.predict(X_test)).clip(min=0)


print("model", root_mean_squared_log_error(y_test,pred1))

# %%
from sklearn.feature_selection import SelectFromModel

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
    learning_rate=0.03
)

    sel_model.fit(X_train_sel,y_train_log, eval_set=[(X_test_sel,y_test_log)],verbose=False)
    pred2 = np.expm1(sel_model.predict(X_test_sel)).clip(min=0)

    rmsle = root_mean_squared_log_error(y_test,pred2)
    # print("threshold", thresh,"features", selected_cols.size, "rmsle", rmsle)
    thres_set[thresh] = rmsle
thres_set.sort_values()

# %%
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

# %%
fig, ax = plt.subplots(figsize=(10, 10))  # (width, height) in inches
xgb.plot_importance(model_fin, ax=ax, importance_type="gain", height=.6)
plt.tight_layout()
# plt.show()

# %%
learning_rates = [0.01, 0.03, 0.05, 0.1, 0.2]

plt.figure(figsize=(9, 5))

for lr in learning_rates:
    m = xgb.XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        early_stopping_rounds=20,
        enable_categorical=True,
        random_state=0,
        n_estimators=1000,
        learning_rate=lr,
    )
    m.fit(
        X_train_sel,
        y_train_log,
        eval_set=[(X_test_sel, y_test_log)],
        verbose=False,
    )

    test_loss = m.evals_result()["validation_0"]["rmse"]
    best_iter = m.best_iteration
    best_score = test_loss[best_iter]

    line, = plt.plot(test_loss, label=f"lr={lr} (best={best_score:.4f} @ {best_iter})")
    plt.scatter(best_iter, best_score, color=line.get_color(), zorder=5)

plt.xlabel("Boosting Round")
plt.ylabel("RMSLE")
plt.title("Test Loss by Learning Rate")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
# plt.show()

# %%
test_df = pd.read_csv("test.csv")
test_df_index = test_df.pop("project_id")
X = test_df.copy()

X["pct_active_days"] = X.active_commit_days / X.project_span_days.replace(0, np.nan)
X["commits_per_day"] = X.num_commits / X.project_span_days.replace(0, np.nan)
X["commits_per_active_dat"] = X.num_commits / X.active_commit_days.replace(0, np.nan)

for col in cat_cols:
    # Check if non-null values are booleans
    non_null_types = set(X[col].dropna().map(type))
    if bool in non_null_types:
        X[col] = X[col].astype("float")  # keeps NaNs as NaN, True->1.0, False->0.0
    else:
        X[col] = X[col].astype("category")

X_sel = X[selected_cols]

pred_test = np.expm1(model_fin.predict(X_sel)).clip(min=0)

predictions = pd.DataFrame(pred_test,index=test_df_index,columns=["hours_spent"])
print(predictions.head())
predictions.to_csv("predictions.csv")