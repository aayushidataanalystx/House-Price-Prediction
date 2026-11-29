# House Price Predictor

A machine learning project that predicts house sale prices using **Linear Regression**. The analysis and model training are implemented in the Jupyter Notebook `house_price_predictor.ipynb`.

## Project Overview

This notebook loads house-property data, explores and cleans it, converts categorical columns into numeric features, trains a Linear Regression model, and evaluates its predictions. It also tests whether applying `StandardScaler` improves the baseline model.

## What Was Done in This Project

1. **Loaded the dataset**
   - Read `HousePricePrediction.csv` into a pandas DataFrame.
   - Inspected the dataset using `shape`, `head()`, `info()`, and `describe()`.
   - The notebook initially reports 2,919 rows and 13 columns.

2. **Cleaned the data**
   - Removed the `Id` column because it is an identifier rather than a house feature.
   - Filled missing values in `SalePrice` with the mean sale price.
   - Removed remaining rows containing null values using `dropna()`.

3. **Encoded categorical features**
   - Applied pandas `get_dummies()` to `MSZoning`, `LotConfig`, `BldgType`, and `Exterior1st`.
   - Used `drop_first=True` to omit the first dummy category from each encoded group.
   - This converted those categorical columns into numeric indicator columns for the model.

4. **Prepared training and testing data**
   - Set `SalePrice` as the target (`Y`).
   - Used all remaining columns as input features (`X`).
   - Split the data into 80% training and 20% testing sets with `random_state=0`.

5. **Trained a Linear Regression model**
   - Created a `LinearRegression` model from scikit-learn.
   - Fit the model on the training data.

6. **Evaluated the model**
   - Generated predictions for the test set.
   - Calculated R², Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and Mean Absolute Percentage Error (MAPE).

7. **Tried feature scaling**
   - Applied `StandardScaler` to the training features.
   - Used the fitted scaler to transform the test features.
   - Trained and evaluated Linear Regression again.
   - In the saved notebook outputs, the scaled and unscaled results are almost identical.

## Results Recorded in the Notebook

| Metric | Linear Regression (without scaling) | Linear Regression (with scaling) |
|---|---:|---:|
| R² Score | 0.3741 | 0.3741 |
| MAE | 30,829.94 | 30,829.94 |
| RMSE | 41,138.56 | 41,138.56 |
| MAPE | 0.1874 (about 18.74%) | 0.1874 (about 18.74%) |

These are the values saved in the notebook's outputs. They indicate that scaling did not materially change the model's measured performance in this run.

## Technologies and Libraries

- Python
- Jupyter Notebook
- pandas
- NumPy
- scikit-learn

## Files Required

Keep these files together in the same working directory:

- `house_price_predictor.ipynb` — notebook containing the analysis and model.
- `HousePricePrediction.csv` — input dataset required by the first notebook cell.

The CSV file is referenced by filename in the notebook but was not included with the notebook provided for preparing this README.

## How to Run

1. Install Python and Jupyter Notebook (or use JupyterLab).
2. Install the required libraries:

   ```bash
   pip install pandas numpy scikit-learn notebook
   ```

3. Place `HousePricePrediction.csv` in the same directory as the notebook.
4. Open Jupyter and launch `house_price_predictor.ipynb`.
5. Run the cells from top to bottom.

## Important Note / Possible Improvement

The notebook fills missing `SalePrice` values with the mean **before** splitting the data. If missing target values represent houses whose sale prices are unknown, those rows should generally not be used as labelled training or test examples. A better approach is to separate rows with known `SalePrice` from rows where it is missing, split only the known-price rows for model training and evaluation, and use the missing-price rows only when making predictions.

For a more reliable evaluation, preprocessing steps such as imputation and scaling should be fitted using training data only (for example, with a scikit-learn pipeline). Further improvements could include testing other regression algorithms and using cross-validation and feature engineering.

## Project Goal

The goal is to build a baseline regression model that learns the relationship between house characteristics and sale price, and to assess its performance on a held-out test split.
