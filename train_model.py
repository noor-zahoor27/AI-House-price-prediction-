import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# Step 1: Load Dataset
# ==========================================

df = pd.read_csv("Housing.csv")

# ==========================================
# Step 2: Display First 5 Rows
# ==========================================

print("=" * 50)
print("First 5 Rows")
print("=" * 50)
print(df.head())

# ==========================================
# Step 3: Dataset Information
# ==========================================

print("\n" + "=" * 50)
print("Dataset Information")
print("=" * 50)
df.info()

# ==========================================
# Step 4: Missing Values
# ==========================================

print("\n" + "=" * 50)
print("Missing Values")
print("=" * 50)
print(df.isnull().sum())

# ==========================================
# Step 5: Statistical Summary
# ==========================================

print("\n" + "=" * 50)
print("Statistical Summary")
print("=" * 50)
print(df.describe())

# ==========================================
# Step 6: Column Names
# ==========================================

print("\nColumns in Dataset:")
print(df.columns.tolist())

# ==========================================
# Step 7: Dataset Shape
# ==========================================

print("\nDataset Shape:")
print(df.shape)

# ==========================================
# Step 8: Data Types
# ==========================================

print("\nData Types:")
print(df.dtypes)

# ==========================================
# Step 9: Unique Values
# ==========================================

print("\nUnique Values in Each Column:")

for column in df.columns:
    print(f"\n{column}")
    print(df[column].unique()[:10])   # Sirf first 10 values

# ==========================================
# Step 10: Duplicate Rows
# ==========================================

print("\nDuplicate Rows:")
print(df.duplicated().sum())

# ==========================================
# Step 11: Remove Address Column
# ==========================================

df = df.drop("Address", axis=1)

print("\nDataset after removing Address column:")
print(df.head())
# ==========================================
# Step 12: Correlation Heatmap
# ==========================================

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="Blues")
plt.title("Correlation Heatmap")
plt.show()

# ==========================================
# Step 13: Price Distribution
# ==========================================

plt.figure(figsize=(8,5))
sns.histplot(df["Price"], bins=30, kde=True)
plt.title("Price Distribution")
plt.xlabel("Price")
plt.ylabel("Count")
plt.show()

# ==========================================
# Step 14: Income vs Price
# ==========================================

plt.figure(figsize=(8,5))
sns.scatterplot(x="Avg. Area Income", y="Price", data=df)
plt.title("Income vs Price")
plt.xlabel("Average Area Income")
plt.ylabel("Price")
plt.show()

# ==========================================
# Step 15: House Age vs Price
# ==========================================

plt.figure(figsize=(8,5))
sns.scatterplot(x="Avg. Area House Age", y="Price", data=df)
plt.title("House Age vs Price")
plt.xlabel("Average Area House Age")
plt.ylabel("Price")
plt.show()

# ==========================================
# Step 16: Features and Target
# ==========================================

X = df.drop("Price", axis=1)
y = df["Price"]

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)
# ==========================================
# Step 17: Train Test Split
# ==========================================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Labels:", y_train.shape)
print("Testing Labels:", y_test.shape)
# ==========================================
# Step 18: Train Linear Regression Model
# ==========================================

from sklearn.linear_model import LinearRegression

# Create the model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("\n" + "=" * 50)
print("Linear Regression Model Trained Successfully!")
print("=" * 50)

# Display Model Coefficients
print("\nModel Coefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature}: {coef:.2f}")

# Display Intercept
print("\nModel Intercept:")
print(model.intercept_)
# ==========================================
# Step 19: Make Predictions
# ==========================================

y_pred = model.predict(X_test)

print("\nFirst 10 Predictions:")
print(y_pred[:10])
# ==========================================
# Step 20: Compare Actual and Predicted Values
# ==========================================

comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\nComparison of Actual vs Predicted Prices:")
print(comparison.head(10))
# ==========================================
# Step 21: Model Evaluation
# ==========================================

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("=" * 50)

print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R2 Score:", r2)

# ==========================================
# Step 22: Save Model
# ==========================================

import joblib

joblib.dump(model, "house_price_model.pkl")

print("\nModel Saved Successfully!")