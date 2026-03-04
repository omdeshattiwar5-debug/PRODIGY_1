import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns

# Load the training data
train_data = pd.read_csv('train.csv')
test_data = pd.read_csv('test.csv')

print("Dataset loaded successfully")
print(f"Training set shape: {train_data.shape}")
print(f"Test set shape: {test_data.shape}")
print("\n" + "="*60)

# Feature selection: Square footage, Bedrooms, and Bathrooms
# Features:
# - GrLivArea: Above grade (ground) living area in square feet
# - BedroomAbvGr: Number of bedrooms above grade
# - FullBath: Number of full bathrooms
# - HalfBath: Number of half bathrooms (we'll convert to full bath equivalent)

# Prepare training data
X_train = train_data[['GrLivArea', 'BedroomAbvGr', 'FullBath', 'HalfBath']].copy()
y_train = train_data['SalePrice'].copy()

# Handle missing values by filling with median
X_train = X_train.fillna(X_train.median())

print("\nTraining Features Summary:")
print(X_train.describe())
print(f"\nTarget variable (SalePrice) Summary:")
print(y_train.describe())

# Split the training data into train and validation sets (80-20 split)
X_train_split, X_val, y_train_split, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)

print(f"\nTraining set size: {X_train_split.shape[0]}")
print(f"Validation set size: {X_val.shape[0]}")
print("\n" + "="*60)

# Create and train the linear regression model
model = LinearRegression()
model.fit(X_train_split, y_train_split)

print("\nLinear Regression Model Trained Successfully!")
print("\nModel Coefficients:")
print(f"  GrLivArea (Square Footage):  ${model.coef_[0]:,.2f} per sqft")
print(f"  BedroomAbvGr (Bedrooms):     ${model.coef_[1]:,.2f} per bedroom")
print(f"  FullBath (Full Bathrooms):   ${model.coef_[2]:,.2f} per full bath")
print(f"  HalfBath (Half Bathrooms):   ${model.coef_[3]:,.2f} per half bath")
print(f"Intercept (Base Price):        ${model.intercept_:,.2f}")

# Make predictions on validation set
y_pred_val = model.predict(X_val)

# Evaluate on validation set
val_mse = mean_squared_error(y_val, y_pred_val)
val_rmse = np.sqrt(val_mse)
val_mae = mean_absolute_error(y_val, y_pred_val)
val_r2 = r2_score(y_val, y_pred_val)

print("\n" + "="*60)
print("Validation Set Performance:")
print(f"  Mean Squared Error (MSE):    ${val_mse:,.2f}")
print(f"  Root Mean Squared Error:     ${val_rmse:,.2f}")
print(f"  Mean Absolute Error (MAE):   ${val_mae:,.2f}")
print(f"  R² Score:                    {val_r2:.4f}")

# Make predictions on the full training set
y_pred_train = model.predict(X_train)
train_r2 = r2_score(y_train, y_pred_train)
train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))

print("\nFull Training Set Performance:")
print(f"  Root Mean Squared Error:     ${train_rmse:,.2f}")
print(f"  R² Score:                    {train_r2:.4f}")

# Prepare test data for submission
X_test = test_data[['GrLivArea', 'BedroomAbvGr', 'FullBath', 'HalfBath']].copy()
X_test = X_test.fillna(X_test.median())

# Make predictions on test set
y_test_pred = model.predict(X_test)

# Create submission file
submission = pd.DataFrame({
    'Id': test_data['Id'],
    'SalePrice': y_test_pred
})

submission.to_csv('submission.csv', index=False)
print("\n" + "="*60)
print("Submission file created: submission.csv")
print(f"Number of predictions: {len(submission)}")

# Display sample predictions
print("\nSample Predictions (First 10):")
print(submission.head(10).to_string(index=False))

# Visualization: Actual vs Predicted (Validation set)
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(y_val, y_pred_val, alpha=0.6, color='blue', edgecolors='k')
plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--', lw=2)
plt.xlabel('Actual Sale Price ($)', fontsize=11)
plt.ylabel('Predicted Sale Price ($)', fontsize=11)
plt.title('Actual vs Predicted Prices (Validation Set)', fontsize=12, fontweight='bold')
plt.grid(alpha=0.3)

# Visualization: Residuals
plt.subplot(1, 2, 2)
residuals = y_val - y_pred_val
plt.scatter(y_pred_val, residuals, alpha=0.6, color='green', edgecolors='k')
plt.axhline(y=0, color='r', linestyle='--', lw=2)
plt.xlabel('Predicted Sale Price ($)', fontsize=11)
plt.ylabel('Residuals ($)', fontsize=11)
plt.title('Residual Plot (Validation Set)', fontsize=12, fontweight='bold')
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
print("\nVisualization saved: model_evaluation.png")
plt.show()

print("\n" + "="*60)
print("Linear Regression Model Implementation Complete!")
print("="*60)