# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load Dataset
data = pd.read_csv("AirQualityUCI.csv", sep=';', decimal=',')

print("Dataset Loaded Successfully")
print(data.head())

# Remove empty columns
data = data.dropna(axis=1, how='all')

# Replace missing values (-200)
data.replace(-200, np.nan, inplace=True)

# Fill missing values with mean
data.fillna(data.mean(numeric_only=True), inplace=True)

# Convert Date and Time
data['Date'] = pd.to_datetime(data['Date'], dayfirst=True, errors='coerce')

# Dataset Info
print("Shape:", data.shape)
print("Columns:", data.columns)
print(data.describe())

# Exploratory Data Analysis
# Histogram of CO
plt.figure()
plt.hist(data['CO(GT)'], bins=20)
plt.title("CO Distribution")
plt.xlabel("CO Concentration")
plt.ylabel("Frequency")
plt.show()

# Correlation Matrix
plt.figure(figsize=(10,8))
sns.heatmap(data.corr(numeric_only=True), cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

# Boxplot for Outliers
plt.figure()
sns.boxplot(data['CO(GT)'])
plt.title("Outliers in CO")
plt.show()

# Feature Engineering
data['Temp_Humidity'] = data['T'] * data['RH']
data['Gas_Ratio'] = data['NO2(GT)'] / (data['CO(GT)'] + 1)

# Prepare Features and Target
X = data.drop(columns=['CO(GT)', 'Date', 'Time'])
y = data['CO(GT)']

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42)

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# Decision Tree Regression
dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

# Model Evaluation
print("\n--- Linear Regression ---")
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_lr)))
print("MAE:", mean_absolute_error(y_test, y_pred_lr))
print("R2:", r2_score(y_test, y_pred_lr))

print("\n--- Decision Tree ---")
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_dt)))
print("MAE:", mean_absolute_error(y_test, y_pred_dt))
print("R2:", r2_score(y_test, y_pred_dt))

# Cross Validation
lr_scores = cross_val_score(lr, X_scaled, y, cv=5)
dt_scores = cross_val_score(dt, X_scaled, y, cv=5)

print("\nCross Validation Results")
print("Linear Regression Mean:", lr_scores.mean())
print("Linear Regression Std:", lr_scores.std())
print("Decision Tree Mean:", dt_scores.mean())
print("Decision Tree Std:", dt_scores.std())

# Residual Plot
plt.figure()
plt.scatter(y_test, y_pred_lr - y_test)
plt.title("Residual Plot - Linear Regression")
plt.xlabel("Actual CO")
plt.ylabel("Residuals")
plt.show()

print("\nProject Completed Successfully")