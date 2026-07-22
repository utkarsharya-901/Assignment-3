# Salary Prediction using Polynomial Regression

## Objective
The objective of this project is to estimate employee salaries based on their position level within a company. Given the non-linear relationship between position level and salary, a Polynomial Regression model (Degree 3) was developed.

## Dataset Link
[Position Salaries Dataset on Kaggle](https://www.kaggle.com/datasets/akram24/position-salaries)

## Libraries Used
* Pandas: Data manipulation and analysis.
* NumPy: Numerical computing.
* Scikit-Learn: Machine learning model development and evaluation.
* Matplotlib: Data visualization.

## Methodology
1. **Data Understanding:** Explored the dataset consisting of `Position`, `Level`, and `Salary`. Identified `Level` as the input feature and `Salary` as the target variable.
2. **Data Preprocessing:** Checked for missing values (none found). Split the dataset into 80% training data and 20% testing data.
3. **Model Development:** Applied `PolynomialFeatures` with a degree of 3 to the input feature. Trained a Linear Regression model on the transformed features.
4. **Model Evaluation:** Evaluated model performance using Mean Absolute Error (MAE), Mean Squared Error (MSE), and the R-squared Score. Created a scatter plot overlaid with the polynomial regression curve.

## Results
* **Mean Absolute Error (MAE):** 62657.44
* **Mean Squared Error (MSE):** 4363402094.02
* **R-squared Score:** 0.8872

*Observations:* 
1. The $R^2$ score of 0.8872 indicates that the model fits the data quite well, explaining approximately 88.7% of the variance in salaries.
2. The polynomial curve smoothly follows the non-linear, exponential-like growth in the actual data points.
3. The model accurately captures the compounding salary increases at higher levels (like Country Manager or CEO) that a straight linear model would under-predict.

## Conclusion
The key finding of this project is that salary does not scale linearly with position level; higher-level positions experience an exponential jump in compensation. The difference between Linear Regression and Polynomial Regression is that Linear Regression assumes a straight-line correlation, whereas Polynomial Regression models non-linear relationships by introducing higher-degree terms, allowing the regression line to curve. One advantage of Polynomial Regression for this specific dataset is its flexibility to accurately map the sharp salary increases at executive levels, preventing extreme under-predictions for senior roles.
