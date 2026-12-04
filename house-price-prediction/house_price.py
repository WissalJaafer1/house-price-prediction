import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

# 1. Load data
df = pd.read_csv("train.csv")

# 2. Pick a few useful features and fill missing values
features = ["OverallQual", "GrLivArea", "GarageCars", "TotalBsmtSF",
            "FullBath", "YearBuilt", "LotArea"]
X = df[features].fillna(df[features].median())
y = df["SalePrice"]

# 3. Split train / test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train the linear regression
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Evaluate with RMSE
rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))
baseline = np.sqrt(mean_squared_error(y_test, [y_train.mean()] * len(y_test)))

print(f"Baseline RMSE (always predict the mean): {baseline:,.0f} $")
print(f"Linear regression RMSE:                  {rmse:,.0f} $")
