import pandas as pd
import xgboost as xgb
import joblib
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(r"D:\projects\score predictor\cricket_data.csv")
print(df.head())
# Feature Engineering
df['run_rate'] = df['total_runs'] / df['overs']
df['wicket_impact'] = df['wickets'] / df['overs']
df['last_5_overs_runs'] = df.groupby('match_id')['runs'].rolling(window=5, min_periods=1).sum().reset_index(0, drop=True)

# Encode categorical features using One-Hot Encoding
df = pd.get_dummies(df, columns=['batting_team', 'bowling_team', 'venue'], drop_first=True)

# Save feature column names for inference
feature_columns = df.columns.drop(['total_runs', 'match_id'])
joblib.dump(feature_columns, "feature_columns.pkl")

# Select input features and target variable
X = df[feature_columns]
y = df['total_runs']

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train & Evaluate Models
lr = LinearRegression()
lr.fit(X_train, y_train)

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

xgb_reg = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
xgb_reg.fit(X_train, y_train)

# Function to Evaluate Models
def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"\n{model_name} Performance:")
    print(f"MAE: {mae:.2f}")
    print(f"MSE: {mse:.2f}")
    print(f"R² Score: {r2:.2f}")

evaluate_model(lr, X_test, y_test, "Linear Regression")
evaluate_model(rf, X_test, y_test, "Random Forest")
evaluate_model(xgb_reg, X_test, y_test, "XGBoost")

# Save the best model
joblib.dump(xgb_reg, "cricket_score_predictor.pkl")
print("Best model saved as cricket_score_predictor.pkl")
