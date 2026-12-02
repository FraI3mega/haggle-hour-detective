# Model for predicting real amount of work

This model has been made to predict the real hours of work someone put into a project, based of a variety of criteria.
The regressor used is XGBoost.
The model first runs on all features, from which the importance of features is extracted.
Then for every value of importance, all equal or higher features are selected, and the RMSLE is calculated.
Then the best selection is chosen for the final model.

## Requirements
Use devenv or ensure that these are installed:
```
Python 3.13 with pandas 3.1.1, scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, CatBoost 1.2.10, NumPy 2.5.5 
```

## How To Run

put your training data into `train.csv` , the data you want to predict for into `test.csv`, run predict.py.
The results will be in predictions.csv