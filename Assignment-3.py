import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

def main():
    print("Task 1: Data Understanding")
    print("--------------------------")
    df = pd.read_csv("Position_Salaries.csv")
    print("First five records:\n", df.head())
    print("\nDataset Information:")
    df.info()
    print("\nSummary Statistics:\n", df.describe())
    
    print("\nInput Feature: Level")
    print("Target Variable: Salary\n")

    print("Task 2: Data Preprocessing")
    print("--------------------------")
    print("Missing values in dataset:\n", df.isnull().sum())
    
    X = df[['Level']].values
    y = df['Salary'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print("\nDataset split into 80% training and 20% testing.")

    print("\nTask 3: Model Development")
    print("-------------------------")
    poly_reg = PolynomialFeatures(degree=3)
    X_poly_train = poly_reg.fit_transform(X_train)
    X_poly_test = poly_reg.transform(X_test)
    
    lin_reg = LinearRegression()
    lin_reg.fit(X_poly_train, y_train)
    
    y_pred = lin_reg.predict(X_poly_test)
    print("Predictions for test dataset:", y_pred)

    print("\nTask 4: Model Evaluation")
    print("------------------------")
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Mean Absolute Error (MAE): {mae:.2f}")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"R2 Score: {r2:.4f}")
    
    # Plotting
    plt.figure(figsize=(8, 5))
    plt.scatter(X, y, color='red', label='Actual Data')
    X_grid = np.arange(float(min(X)), float(max(X)), 0.1).reshape(-1, 1)
    plt.plot(X_grid, lin_reg.predict(poly_reg.transform(X_grid)), color='blue', label='Polynomial Regression (Degree 3)')
    plt.title('Salary Prediction (Polynomial Regression)')
    plt.xlabel('Position Level')
    plt.ylabel('Salary')
    plt.legend()
    plt.savefig('polynomial_regression_curve.png')
    print("\nPlot saved as 'polynomial_regression_curve.png'")
    
if __name__ == '__main__':
    main()
