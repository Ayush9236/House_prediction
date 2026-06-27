import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LinearRegression 
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from data import df
import joblib

X=df.drop('Price', axis=1)
y=df['Price']
if "Property_ID" in X.columns:
    X = X.drop('Property_ID', axis=1)
numerical_features = X.select_dtypes(include=["number"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns
categorical_transformer=Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore'))])
numerical_transformer=Pipeline(steps=[
    ('scaler', StandardScaler())])
preprocessor = ColumnTransformer([
    ('num', numerical_transformer, numerical_features),
    ('cat', categorical_transformer, categorical_features)
])

pipe = Pipeline([('preprocessor',preprocessor),('regressor', LinearRegression())])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R-squared:", r2_score(y_test, y_pred))
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
pipe_rf = Pipeline([('preprocessor',preprocessor),('model', RandomForestRegressor(random_state=42))])
params={
    'model__n_estimators':[100,200,300],
    'model__max_depth':[10,20,30],
    'model__min_samples_split':[2,5,10],}
grid=GridSearchCV(pipe_rf,params,cv=5,scoring='neg_mean_squared_error',n_jobs=-1)
grid.fit(X_train,y_train)
print("Best params:", grid.best_params_)
print("Best score:", grid.best_score_)
y_pred_grid = grid.predict(X_test)
print("Grid MSE:", mean_squared_error(y_test, y_pred_grid))
print("Grid R2:", r2_score(y_test, y_pred_grid))
joblib.dump(grid.best_estimator_, 'best_model.pkl')