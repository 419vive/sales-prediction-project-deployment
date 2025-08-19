# Simple Model Training - Create and Save XGBoost Model
# This script trains a basic XGBoost model and saves it for the Streamlit app

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor
import pickle
import os

print("🚀 Starting simple model training...")

# Load the data
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "Advertising.csv")
df = pd.read_csv(csv_path)
print("✅ Data loaded successfully!")

# Clean data - remove unnecessary column
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)
    print("✅ Removed unnecessary column")

# Prepare features and target
y = df['Sales']
X = df.drop(['Sales'], axis=1)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("✅ Data split into training and testing sets")

# Scale the features
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✅ Features scaled using MinMaxScaler")

# Train XGBoost model with simple parameters
xgb_model = XGBRegressor(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42
)

xgb_model.fit(X_train_scaled, y_train)
print("✅ XGBoost model trained successfully!")

# Make predictions
y_pred_train = xgb_model.predict(X_train_scaled)
y_pred_test = xgb_model.predict(X_test_scaled)

# Calculate performance
from sklearn.metrics import mean_squared_error, r2_score
train_mse = mean_squared_error(y_train, y_pred_train)
test_mse = mean_squared_error(y_test, y_pred_test)
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)

print(f"\n📊 Model Performance:")
print(f"Training MSE: {train_mse:.2f}")
print(f"Testing MSE: {test_mse:.2f}")
print(f"Training R2 Score: {train_r2:.4f}")
print(f"Testing R2 Score: {test_r2:.4f}")

# Save the model and scaler
with open('best_xgboost_model.pkl', 'wb') as model_file:
    pickle.dump(xgb_model, model_file)
print("✅ XGBoost model saved as 'best_xgboost_model.pkl'")

with open('scaler.pkl', 'wb') as scaler_file:
    pickle.dump(scaler, scaler_file)
print("✅ Scaler saved as 'scaler.pkl'")

print("\n🎯 Model training completed! Ready for Streamlit deployment!")
