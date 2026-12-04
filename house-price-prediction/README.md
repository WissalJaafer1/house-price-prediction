# House Price Prediction

Predict house prices (Kaggle "House Prices" dataset) with a simple linear regression, evaluated with RMSE.

## Results
| Model | RMSE |
|---|---|
| Baseline (predict the mean) | 87,619 $ |
| Linear regression | 39,584 $ |

## Run
```
pip install -r requirements.txt
python house_price.py
```

## Steps
1. Load `train.csv`
2. Select 7 features (quality, living area, garage, basement, bathrooms, year built, lot area) and fill missing values with the median
3. Split 80% train / 20% test
4. Train `LinearRegression`
5. Evaluate with RMSE vs a baseline
