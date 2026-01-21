import pandas as pd
import numpy as np
import pickle
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")


df = pd.read_csv("insurance.csv")


df["bmi_category"] = pd.cut(
    df["bmi"],
    bins=[0, 18.5, 25, 30, 35, 100],
    labels=["under", "normal", "over", "obese", "extreme"]
)

df.drop("bmi", axis=1, inplace=True)


X = df.drop("charges", axis=1)
y = df["charges"]


num_features = ["age", "children"]
cat_features = ["sex", "smoker", "region", "bmi_category"]


preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)
])


rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    max_depth=10,
    min_samples_split=5,
    n_jobs=-1
)


pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("model", rf_model)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(X_train.shape, X_test.shape)


pipe.fit(X_train, y_train)


y_pred = pipe.predict(X_test)


rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")


with open("rf_model.pkl", "wb") as f:
    pickle.dump(pipe, f)

print("Model saved as rf_model.pkl")
