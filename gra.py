import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb

# Load and preprocess data
df = pd.read_csv('academic_enrollment_dataset.csv')
df['Date'] = df['Year'].astype(str) + '-' + df['Semester']
df = df.sort_values(['Year', 'Semester'], key=lambda x: x.map({'Spring': 0, 'Summer': 1, 'Fall': 2}))

# Feature Engineering
# 1. Lag features for Graduation_Rate
for lag in [1, 2, 3]:  # Use 3 previous semesters
    df[f'Graduation_Rate_Lag{lag}'] = df['Graduation_Rate'].shift(lag)

# 2. Semester as a categorical feature
df['Semester_Code'] = df['Semester'].map({'Spring': 0, 'Summer': 1, 'Fall': 2})

# 3. Rolling average (seasonal trend)
df['Graduation_Rate_Rolling'] = df['Graduation_Rate'].rolling(window=4).mean()

# 4. Include enrollment and demographics
features = [
    'Year', 'Semester_Code', 'Enrolled_Students', 'Mean_Age',
    'Male_Count', 'Female_Count', 'Graduation_Rate_Lag1',
    'Graduation_Rate_Lag2', 'Graduation_Rate_Lag3',
    'Graduation_Rate_Rolling'
]

# Target variable
target = 'Graduation_Rate'

# Drop missing values from lag/rolling features
df.dropna(inplace=True)

# Split data (80% train, 20% test - no shuffling for time series)
X = df[features]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# Train LightGBM model
model = lgb.LGBMRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    num_leaves=10,
    random_state=42,
    verbosity=-1  # Suppresses LightGBM logs (set to 1 for detailed logs)
)

# Fit the model with early stopping
model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    eval_metric='mae',
    callbacks=[lgb.early_stopping(stopping_rounds=20)]
)

# Predictions
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

# Metrics
print(f"Train MAE: {mean_absolute_error(y_train, train_pred):.3f}")
print(f"Test MAE: {mean_absolute_error(y_test, test_pred):.3f}")
print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, test_pred)):.3f}")
print(f"Test R²: {r2_score(y_test, test_pred):.3f}")

# Feature importance
lgb.plot_importance(model, figsize=(10, 6))
plt.show()

# Forecast future values (2025 Summer to 2030 Fall)
future_steps = 17
forecast = []
last_row = df.iloc[-1][features].values.reshape(1, -1)

for _ in range(future_steps):
    # Predict next step
    pred = model.predict(last_row)[0]
    forecast.append(pred)
    
    # Update features for next prediction
    new_year = last_row[0, 0] + 0.25  # Increment year by 0.25 (3 months)
    new_semester = (last_row[0, 1] + 1) % 3  # Cycle through semesters
    new_lag1 = pred
    new_lag2 = last_row[0, 6]  # Previous lag1 becomes lag2
    new_lag3 = last_row[0, 7]  # Previous lag2 becomes lag3
    new_rolling = (pred + last_row[0, 6] + last_row[0, 7]) / 3  # Update rolling avg
    
    # Assume other features (Enrolled_Students, Mean_Age) remain constant
    last_row = np.array([[
        new_year, new_semester, last_row[0, 2], last_row[0, 3],
        last_row[0, 4], last_row[0, 5], new_lag1, new_lag2, new_lag3, new_rolling
    ]])

# Generate forecast dates
forecast_dates = []
year = 2025
semesters = ['Summer', 'Fall']
for _ in range(future_steps):
    for sem in semesters.copy():
        forecast_dates.append(f"{year}-{sem}")
        if sem == 'Fall':
            year += 1
            semesters = ['Spring', 'Summer', 'Fall']
    if len(forecast_dates) >= future_steps:
        break
forecast_dates = forecast_dates[:future_steps]

# Visualize results
plt.figure(figsize=(15, 6))

# Historical data
plt.plot(df['Date'], df['Graduation_Rate'], 'b-', label='Historical Data')

# Forecast
plt.plot(forecast_dates, forecast, 'ro--', markersize=5, label='Forecast')

plt.title('Graduation Rate Forecast (2025 Summer - 2030 Fall)')
plt.xlabel('Year-Semester')
plt.ylabel('Graduation Rate (%)')
plt.xticks(rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Forecast table
forecast_df = pd.DataFrame({
    'Year': [d.split('-')[0] for d in forecast_dates],
    'Semester': [d.split('-')[1] for d in forecast_dates],
    'Forecasted_Graduation_Rate': np.round(forecast, 2)
})

print("\nGraduation Rate Forecast:")
print(forecast_df.to_string(index=False))