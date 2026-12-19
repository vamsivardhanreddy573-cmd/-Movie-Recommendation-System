# House Price Prediction Project

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
import streamlit as st
import joblib

print("--------------------------------")
print("HOUSE PRICE PREDICTION PROJECT")
print("--------------------------------")

print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)

print("--------------------------------")
print("All Libraries Imported Successfully!")
print("--------------------------------")
import numpy as np

print("NumPy imported successfully")
import numpy as np

house_prices = np.array([2500000, 3500000, 4500000, 5500000, 6500000])

print(house_prices)
import numpy as np

prices = np.array([2500000, 3500000, 4500000, 5500000, 6500000])

print("Total Price:", np.sum(prices))

print("Average Price:", np.mean(prices))

print("Maximum Price:", np.max(prices))

print("Minimum Price:", np.min(prices))
import numpy as np

prices = np.array([2500000, 3500000, 4500000, 5500000, 6500000])

expensive_houses = prices[prices > 4000000]

print(expensive_houses)
import pandas as pd

print("Pandas imported successfully")
import pandas as pd

data = {
    "House": ["A", "B", "C", "D", "E"],
    "Area": [1000, 1200, 1500, 1800, 2000],
    "Bedrooms": [2, 2, 3, 3, 4],
    "Price": [2500000, 3500000, 4500000, 5500000, 6500000]
}

df = pd.DataFrame(data)
print(df[["Area", "Bedrooms", "Price"]])
sorted_data = df.sort_values(by="Price", ascending=False)

print(sorted_data)

print(df)
print(df.head())
print(df.tail())
print(df.shape)
print(df.columns)
print(df.info())
print(df.describe())
print(df["Price"])
expensive = df[df["Price"] > 4000000]

print(expensive)
average_price = df["Price"].mean()

print("Average House Price:", average_price)
print(df.isnull().sum())
import numpy as np
import pandas as pd

# House Information

data = {
    "Location": ["Hyderabad", "Bangalore", "Chennai",
                 "Mumbai", "Delhi", "Hyderabad"],

    "Area": [1000, 1500, 1200, 2000, 1800, 2500],

    "Bedrooms": [2, 3, 2, 4, 3, 4],

    "Bathrooms": [1, 2, 2, 3, 2, 3],

    "Price": [2500000, 4500000, 3500000,
              8500000, 6500000, 7500000]
}

# Create DataFrame

df = pd.DataFrame(data)

print("\nHOUSE PRICE DATASET")
print(df)

# Average Price

print("\nAverage House Price:")
print(np.mean(df["Price"]))

# Maximum Price

print("\nMaximum House Price:")
print(np.max(df["Price"]))

# Minimum Price

print("\nMinimum House Price:")
print(np.min(df["Price"]))

# Houses Above 50 Lakhs

print("\nHouses Above 50 Lakhs:")

expensive = df[df["Price"] > 5000000]

print(expensive)

# Average Area

print("\nAverage House Area:")
print(df["Area"].mean())

# Location Analysis

print("\nAverage Price by Location:")

print(df.groupby("Location")["Price"].mean())

print("\nAnalysis Completed Successfully!")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("Dataset/train.csv")

print(df)
print(df.head())
print(df.tail())
print("Dataset Shape:", df.shape)
print(df.columns)
print(df.info())
print(df.describe())
numerical_columns = df.select_dtypes(include=np.number)

print(numerical_columns.columns)
categorical_columns = df.select_dtypes(include="object")

print(categorical_columns.columns)
missing_values = df.isnull().sum()

print(missing_values)
missing = df.isnull().sum()

missing = missing[missing > 0]

print(missing)
missing_percentage = (df.isnull().sum() / len(df)) * 100

print(missing_percentage[missing_percentage > 0].sort_values(ascending=False))
print("Average House Price:", df["SalePrice"].mean())
print("Maximum House Price:", df["SalePrice"].max())
print("Minimum House Price:", df["SalePrice"].min())
print("Median House Price:", df["SalePrice"].median())
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 5))

sns.histplot(df["SalePrice"], kde=True)

plt.title("House Price Distribution")

plt.xlabel("House Price")

plt.ylabel("Number of Houses")

plt.show()
plt.figure(figsize=(10, 5))

plt.scatter(df["GrLivArea"], df["SalePrice"])

plt.title("Living Area vs House Price")

plt.xlabel("Living Area (Square Feet)")

plt.ylabel("Sale Price")

plt.show()
plt.figure(figsize=(10, 5))

sns.boxplot(x="BedroomAbvGr", y="SalePrice", data=df)

plt.title("Bedrooms vs House Price")

plt.xlabel("Number of Bedrooms")

plt.ylabel("Sale Price")

plt.show()
plt.figure(figsize=(12, 8))

correlation = df.select_dtypes(include=np.number).corr()

sns.heatmap(correlation, cmap="coolwarm")

plt.title("House Price Correlation Heatmap")

plt.show()
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# STEP 1: Load Dataset

df = pd.read_csv("Dataset/train.csv")

print("\nHOUSE PRICE DATASET")

print(df.head())

# STEP 2: Dataset Shape

print("\nDataset Shape:")

print(df.shape)

# STEP 3: Dataset Information

print("\nDataset Information:")

df.info()

# STEP 4: Statistical Summary

print("\nStatistical Summary:")

print(df.describe())

# STEP 5: Column Names

print("\nColumn Names:")

print(df.columns.tolist())

# STEP 6: Numerical Columns

print("\nNumerical Columns:")

print(df.select_dtypes(include=np.number).columns.tolist())

# STEP 7: Categorical Columns

print("\nCategorical Columns:")

print(df.select_dtypes(include="object").columns.tolist())

# STEP 8: Missing Values

print("\nMissing Values:")

print(df.isnull().sum())

# STEP 9: Missing Value Percentage

print("\nMissing Value Percentage:")

missing_percentage = (df.isnull().sum() / len(df)) * 100

print(missing_percentage[missing_percentage > 0])

# STEP 10: House Price Analysis

print("\nAverage House Price:")

print(df["SalePrice"].mean())

print("\nMaximum House Price:")

print(df["SalePrice"].max())

print("\nMinimum House Price:")

print(df["SalePrice"].min())

# STEP 11: House Price Distribution

plt.figure(figsize=(10, 5))

sns.histplot(df["SalePrice"], kde=True)

plt.title("House Price Distribution")

plt.show()

# STEP 12: Area vs Price

plt.figure(figsize=(10, 5))

plt.scatter(df["GrLivArea"], df["SalePrice"])

plt.title("Area vs House Price")

plt.xlabel("Living Area")

plt.ylabel("Sale Price")

plt.show()

# STEP 13: Bedrooms vs Price

plt.figure(figsize=(10, 5))

sns.boxplot(x="BedroomAbvGr", y="SalePrice", data=df)

plt.title("Bedrooms vs House Price")

plt.show()

# STEP 14: Correlation Heatmap

plt.figure(figsize=(12, 8))

correlation = df.select_dtypes(include=np.number).corr()

sns.heatmap(correlation, cmap="coolwarm")

plt.title("Correlation Heatmap")

plt.show()

print("\nDAY 3 COMPLETED SUCCESSFULLY!")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("Dataset/train.csv")

print(df.head())
missing = df.isnull().sum()

print(missing)
missing = df.isnull().sum()

print(missing[missing > 0])
missing_percentage = (df.isnull().sum() / len(df)) * 100

print(missing_percentage[missing_percentage > 0])
numerical_columns = df.select_dtypes(include=np.number).columns

for column in numerical_columns:

    if column != "SalePrice":

        df[column] = df[column].fillna(df[column].median())

print("Numerical missing values handled")
categorical_columns = df.select_dtypes(include="object").columns

for column in categorical_columns:

    if df[column].isnull().any():

        df[column] = df[column].fillna(df[column].mode()[0])

print("Categorical missing values handled")
print("Duplicate Rows:", df.duplicated().sum())
df = df.drop_duplicates()

print("Duplicates Removed")
plt.figure(figsize=(8, 5))

sns.boxplot(x=df["SalePrice"])

plt.title("House Price Outliers")

plt.show()
Q1 = df["SalePrice"].quantile(0.25)

Q3 = df["SalePrice"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR

upper_limit = Q3 + 1.5 * IQR

outliers = df[
    (df["SalePrice"] < lower_limit) |
    (df["SalePrice"] > upper_limit)
]

print("Number of Outliers:", len(outliers))
sample = pd.DataFrame({
    "Location": ["Hyderabad", "Bangalore", "Chennai"]
})

encoded = pd.get_dummies(sample, columns=["Location"], dtype=int)

print(encoded)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# STEP 1: Load Dataset

df = pd.read_csv("Dataset/train.csv")

print("Original Dataset Shape:", df.shape)

# STEP 2: Find Missing Values

print("\nMissing Values:")

print(df.isnull().sum())

# STEP 3: Numerical Missing Values

numerical_columns = df.select_dtypes(
    include=np.number
).columns

for column in numerical_columns:

    if column != "SalePrice":

        df[column] = df[column].fillna(
            df[column].median()
        )

print("\nNumerical Missing Values Handled")

# STEP 4: Categorical Missing Values

categorical_columns = df.select_dtypes(
    include="object"
).columns

for column in categorical_columns:

    if df[column].isnull().any():

        df[column] = df[column].fillna(
            df[column].mode()[0]
        )

print("Categorical Missing Values Handled")

# STEP 5: Remove Duplicates

print("\nDuplicates Before:", df.duplicated().sum())

df = df.drop_duplicates()

print("Duplicates After:", df.duplicated().sum())

# STEP 6: Check Missing Values Again

print("\nRemaining Missing Values:")

print(df.isnull().sum().sum())

# STEP 7: Identify Outliers

Q1 = df["SalePrice"].quantile(0.25)

Q3 = df["SalePrice"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR

upper_limit = Q3 + 1.5 * IQR

outliers = df[
    (df["SalePrice"] < lower_limit) |
    (df["SalePrice"] > upper_limit)
]

print("\nNumber of Price Outliers:", len(outliers))

# STEP 8: Visualize Outliers

plt.figure(figsize=(8, 5))

sns.boxplot(x=df["SalePrice"])

plt.title("House Price Outliers")

plt.show()

# STEP 9: Save Clean Dataset

df.to_csv("Dataset/cleaned_house_data.csv", index=False)

print("\nCleaned Dataset Saved Successfully!")

print("Final Dataset Shape:", df.shape)

print("\nDAY 4 COMPLETED SUCCESSFULLY!")
selected_columns = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "YearBuilt",
    "BedroomAbvGr",
    "LotArea",
    "SalePrice"
]

df = df[selected_columns]

print(df.head())
correlation = df.corr()

print(correlation["SalePrice"].sort_values(ascending=False))
plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("House Price Correlation")

plt.show()
df["HouseAge"] = 2010 - df["YearBuilt"]

print(df[["YearBuilt", "HouseAge"]].head())
# Handle HalfBath column safely

if "HalfBath" not in df.columns:
    df["HalfBath"] = 0
else:
    df["HalfBath"] = df["HalfBath"].fillna(0)

# Create Total Bathrooms

df["TotalBathrooms"] = (
    df["FullBath"] + 0.5 * df["HalfBath"]
)

# Create Total Area

df["TotalArea"] = (
    df["GrLivArea"] + df["TotalBsmtSF"]
)

print("Feature Engineering Completed!")

print(df[["FullBath", "HalfBath", "TotalBathrooms"]].head())
df["TotalArea"] = (
    df["GrLivArea"] +
    df["TotalBsmtSF"]
)

print(df[["GrLivArea", "TotalBsmtSF", "TotalArea"]].head())
correlation = df.corr(numeric_only=True)

price_correlation = correlation["SalePrice"].sort_values(
    ascending=False
)

print(price_correlation)
plt.figure(figsize=(10, 6))

price_correlation.drop("SalePrice").sort_values().plot(
    kind="barh"
)

plt.title("Feature Correlation with House Price")

plt.xlabel("Correlation")

plt.show()
X = df.drop("SalePrice", axis=1)

y = df["SalePrice"]

print("Input Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# STEP 1: Load Dataset

df = pd.read_csv("Dataset/cleaned_house_data.csv")

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

print("Original Dataset:")
print(df.head())

print("\nAvailable Columns:")
print(df.columns.tolist())

# STEP 2: Check and Select Important Features

selected_columns = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "YearBuilt",
    "BedroomAbvGr",
    "LotArea",
    "SalePrice"
]

# Check required columns
missing_columns = [
    col for col in selected_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# HalfBath is optional
if "HalfBath" in df.columns:
    selected_columns.append("HalfBath")
    has_halfbath = True
else:
    has_halfbath = False
    print("\nWarning: HalfBath column not found.")
    print("TotalBathrooms will use FullBath only.")

df = df[selected_columns].copy()

print("\nSelected Features:")
print(df.head())

# STEP 3: Handle Missing Values

df["HalfBath"] = (
    df["HalfBath"].fillna(0)
    if has_halfbath
    else 0
)

df = df.dropna(
    subset=[
        "OverallQual",
        "GrLivArea",
        "GarageCars",
        "TotalBsmtSF",
        "FullBath",
        "YearBuilt",
        "BedroomAbvGr",
        "LotArea",
        "SalePrice"
    ]
)

# STEP 4: Feature Engineering

df["HouseAge"] = 2010 - df["YearBuilt"]

df["TotalBathrooms"] = (
    df["FullBath"] + 0.5 * df["HalfBath"]
)

df["TotalArea"] = (
    df["GrLivArea"] + df["TotalBsmtSF"]
)

print("\nNew Features Created:")
print(df.head())

# STEP 5: Correlation Analysis

correlation = df.corr(numeric_only=True)

print("\nCorrelation with SalePrice:")

print(
    correlation["SalePrice"].sort_values(
        ascending=False
    )
)

# STEP 6: Correlation Heatmap

plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("House Price Correlation")

plt.tight_layout()
plt.show()

# STEP 7: Feature Importance Visualization

price_correlation = correlation["SalePrice"].drop(
    "SalePrice"
).sort_values()

plt.figure(figsize=(10, 6))

price_correlation.plot(kind="barh")

plt.title("Feature Correlation with House Price")
plt.xlabel("Correlation")
plt.ylabel("Features")

plt.tight_layout()
plt.show()

# STEP 8: Separate X and y

X = df.drop("SalePrice", axis=1)

y = df["SalePrice"]

print("\nInput Features Shape:", X.shape)
print("Target Variable Shape:", y.shape)

# STEP 9: Save Feature Engineered Dataset

os.makedirs("Dataset", exist_ok=True)

df.to_csv(
    "Dataset/feature_engineered_data.csv",
    index=False
)

print("\nFeature Dataset Saved Successfully!")

print("\nFinal Dataset Shape:", df.shape)

print("\nDAY 5 COMPLETED SUCCESSFULLY!")
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import joblib

# Step 1: Load dataset
df = pd.read_csv("Dataset/feature_engineered_data.csv")

print("Dataset Loaded Successfully")

# Step 2: Select input features
features = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "HalfBath",
    "YearBuilt",
    "BedroomAbvGr",
    "LotArea",
    "HouseAge",
    "TotalBathrooms",
    "TotalArea"
]

X = df[features]

# Step 3: Select target variable
y = df["SalePrice"]

# Step 4: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Step 5: Create Linear Regression model
model = LinearRegression()

# Step 6: Train model
model.fit(X_train, y_train)

print("Model Training Completed!")

# Step 7: Make predictions
y_pred = model.predict(X_test)

print("\nActual Prices:")
print(y_test.head())

print("\nPredicted Prices:")
print(y_pred[:5])

# Step 8: Evaluate model
mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Step 9: Save model
joblib.dump(model, "models/house_price_model.pkl")

print("\nModel Saved Successfully!")

print("DAY 7 COMPLETED SUCCESSFULLY!")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# STEP 1: Load Dataset

df = pd.read_csv("Dataset/cleaned_house_data.csv")

df.columns = df.columns.str.strip()

print("Original Dataset:")
print(df.head())

print("\nAvailable Columns:")
print(df.columns.tolist())

# STEP 2: Select Important Features

selected_columns = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "YearBuilt",
    "BedroomAbvGr",
    "LotArea",
    "SalePrice"
]

# Check required columns

missing_columns = [
    col for col in selected_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Check HalfBath column

if "HalfBath" in df.columns:
    selected_columns.append("HalfBath")
    has_halfbath = True
else:
    has_halfbath = False
    print("\nWarning: HalfBath column not found.")

df = df[selected_columns].copy()

# STEP 3: Convert Columns to Numeric

for col in selected_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# STEP 4: Handle Missing Values

df = df.dropna(
    subset=[
        "OverallQual",
        "GrLivArea",
        "GarageCars",
        "TotalBsmtSF",
        "FullBath",
        "YearBuilt",
        "BedroomAbvGr",
        "LotArea",
        "SalePrice"
    ]
)

if has_halfbath:
    df["HalfBath"] = df["HalfBath"].fillna(0)
else:
    df["HalfBath"] = 0

print("\nCleaned Dataset Shape:", df.shape)

# STEP 5: Feature Engineering

df["HouseAge"] = 2010 - df["YearBuilt"]

df["TotalBathrooms"] = (
    df["FullBath"] + 0.5 * df["HalfBath"]
)

df["TotalArea"] = (
    df["GrLivArea"] + df["TotalBsmtSF"]
)

print("\nNew Features Created:")
print(df.head())

# STEP 6: Correlation Analysis

correlation = df.corr(numeric_only=True)

print("\nCorrelation with SalePrice:")

print(
    correlation["SalePrice"].sort_values(
        ascending=False
    )
)

# STEP 7: Correlation Heatmap

plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("House Price Correlation")

plt.tight_layout()
plt.show()

# STEP 8: Feature Correlation Visualization

price_correlation = correlation[
    "SalePrice"
].drop("SalePrice").sort_values()

plt.figure(figsize=(10, 6))

price_correlation.plot(kind="barh")

plt.title("Feature Correlation with House Price")
plt.xlabel("Correlation")
plt.ylabel("Features")

plt.tight_layout()
plt.show()

# STEP 9: Separate X and y

X = df.drop("SalePrice", axis=1)

y = df["SalePrice"]

print("\nInput Features Shape:", X.shape)

print("Target Variable Shape:", y.shape)

# STEP 10: Save Feature Engineered Dataset

os.makedirs("Dataset", exist_ok=True)

df.to_csv(
    "Dataset/feature_engineered_data.csv",
    index=False
)

print("\nFeature Dataset Saved Successfully!")

print("\nFinal Dataset Shape:", df.shape)

print("\nDAY 5 COMPLETED SUCCESSFULLY!")

import joblib

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Step 1: Load dataset

df = pd.read_csv("Dataset/feature_engineered_data.csv")

print("Dataset Loaded Successfully!")


# Step 2: Select features

features = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "HalfBath",
    "YearBuilt",
    "BedroomAbvGr",
    "LotArea",
    "HouseAge",
    "TotalBathrooms",
    "TotalArea"
]

X = df[features]

y = df["SalePrice"]


# Step 3: Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Step 4: Create Random Forest

rf = RandomForestRegressor(
    random_state=42,
    n_jobs=-1
)


# Step 5: Define parameters

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}


# Step 6: Apply GridSearchCV

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=-1,
    verbose=1
)


# Step 7: Train and find best parameters

print("\nStarting Hyperparameter Tuning...")

grid_search.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid_search.best_params_)


# Step 8: Get best model

best_model = grid_search.best_estimator_


# Step 9: Make predictions

y_pred = best_model.predict(X_test)


# Step 10: Evaluate model

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)


print("\nIMPROVED RANDOM FOREST PERFORMANCE")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)


# Step 11: Save improved model

joblib.dump(
    best_model,
    "models/best_house_price_model.pkl"
)

print("\nImproved Model Saved Successfully!")

print("\nDAY 9 COMPLETED!")
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Step 1: Load dataset

df = pd.read_csv("Dataset/feature_engineered_data.csv")

print("Dataset Loaded Successfully!")


# Step 2: Select features

features = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "HalfBath",
    "YearBuilt",
    "BedroomAbvGr",
    "LotArea",
    "HouseAge",
    "TotalBathrooms",
    "TotalArea"
]

X = df[features]

y = df["SalePrice"]


# Step 3: Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Step 4: Create Random Forest

rf = RandomForestRegressor(
    random_state=42,
    n_jobs=-1
)


# Step 5: Define parameters

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}


# Step 6: Apply GridSearchCV

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring="neg_mean_absolute_error",
    n_jobs=-1,
    verbose=1
)


# Step 7: Train and find best parameters

print("\nStarting Hyperparameter Tuning...")

grid_search.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid_search.best_params_)


# Step 8: Get best model

best_model = grid_search.best_estimator_


# Step 9: Make predictions

y_pred = best_model.predict(X_test)


# Step 10: Evaluate model

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)


print("\nIMPROVED RANDOM FOREST PERFORMANCE")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)


# Step 11: Save improved model

joblib.dump(
    best_model,
    "models/best_house_price_model.pkl"
)

print("\nImproved Model Saved Successfully!")

print("\nDAY 9 COMPLETED!")
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# STEP 1: Load Dataset

df = pd.read_csv(
    "Dataset/feature_engineered_data.csv"
)

df.columns = df.columns.str.strip()

print("Dataset Loaded Successfully!")

# STEP 2: Select Features

features = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "YearBuilt",
    "BedroomAbvGr",
    "LotArea",
    "HouseAge",
    "TotalBathrooms",
    "TotalArea"
]

# Check HalfBath column

if "HalfBath" in df.columns:
    features.insert(5, "HalfBath")

# Check required columns

required_columns = features + ["SalePrice"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

# STEP 3: Prepare Dataset

df = df[required_columns].copy()

df = df.apply(
    pd.to_numeric,
    errors="coerce"
)

df = df.dropna()

print("\nClean Dataset Shape:", df.shape)

# STEP 4: Separate Features and Target

X = df[features]

y = df["SalePrice"]

print("\nInput Features Shape:", X.shape)

print("Target Variable Shape:", y.shape)

# STEP 5: Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:", X_train.shape)

print("Testing Data:", X_test.shape)

# STEP 6: Create Random Forest Model

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# STEP 7: Train Model

model.fit(X_train, y_train)

print("\nRandom Forest Training Completed!")

# STEP 8: Make Predictions

y_pred = model.predict(X_test)

print("\nActual House Prices:")
print(y_test.head())

print("\nPredicted House Prices:")
print(y_pred[:5])

# STEP 9: Evaluate Model

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")

print("MAE:", mae)

print("MSE:", mse)

print("RMSE:", rmse)

print("R2 Score:", r2)

# STEP 10: Feature Importance

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")

print(importance)

# STEP 11: Save Model

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/random_forest_model.pkl"
)

print("\nRandom Forest Model Saved Successfully!")

print("\nModel Path:")
print("models/random_forest_model.pkl")

print("\nDAY 8 COMPLETED SUCCESSFULLY!")
# Handle HalfBath column safely

import pandas as pd
import joblib
import os

# Step 1: Load saved model

model_path = "models/best_house_price_model.pkl"

if not os.path.exists(model_path):
    raise FileNotFoundError(
        "Model not found. Run day9.py first."
    )

model = joblib.load(model_path)

print("House Price Prediction Model Loaded Successfully!")


# Step 2: Get house details from user

# HOUSE PRICE PREDICTION

print("\n========== ENTER HOUSE DETAILS ==========")

try:
    overall_quality = int(
        input("Enter house quality (1-10): ")
    )

    gr_liv_area = float(
        input("Enter living area (sq ft): ")
    )

    garage_cars = int(
        input("Enter garage cars: ")
    )

    total_bsmt_sf = float(
        input("Enter basement area (sq ft): ")
    )

    full_bath = int(
        input("Enter full bathrooms: ")
    )

    year_built = int(
        input("Enter year built: ")
    )

    bedroom_abvgr = int(
        input("Enter number of bedrooms: ")
    )

    lot_area = float(
        input("Enter lot area: ")
    )

    house_age = 2010 - year_built

    total_bathrooms = full_bath

    total_area = gr_liv_area + total_bsmt_sf

    # Prepare prediction data

    input_data = {
        "OverallQual": overall_quality,
        "GrLivArea": gr_liv_area,
        "GarageCars": garage_cars,
        "TotalBsmtSF": total_bsmt_sf,
        "FullBath": full_bath,
        "YearBuilt": year_built,
        "BedroomAbvGr": bedroom_abvgr,
        "LotArea": lot_area,
        "HouseAge": house_age,
        "TotalBathrooms": total_bathrooms,
        "TotalArea": total_area
    }

    # Match the model's training features

    input_df = pd.DataFrame([input_data])

    model_features = list(model.feature_names_in_)

    input_df = input_df[model_features]
    input_df = input_df.reindex(
    columns=model_features,
    fill_value=0
)
    ## STEP: HOUSE PRICE PREDICTION
    predicted_price = model.predict(input_df)

    print("\nPredicted House Price:")
    print(round(predicted_price[0], 2))

except ValueError as e:
    print("Invalid input:", e)

except Exception as e:
    print("Prediction error:", e)

import pandas as pd
import joblib

print("\n========== HOUSE PRICE PREDICTION ==========")

# Load trained model

model = joblib.load(
    "models/random_forest_model.pkl"
)

print("Model Loaded Successfully!")

try:

    # Get house details

    overall_quality = int(
        input("Enter house quality (1-10): ")
    )

    gr_liv_area = float(
        input("Enter living area: ")
    )

    garage_cars = int(
        input("Enter garage cars: ")
    )

    total_bsmt_sf = float(
        input("Enter basement area: ")
    )

    full_bath = int(
        input("Enter full bathrooms: ")
    )

    half_bath = int(
        input("Enter half bathrooms: ")
    )

    year_built = int(
        input("Enter year built: ")
    )

    bedroom_abvgr = int(
        input("Enter number of bedrooms: ")
    )

    lot_area = float(
        input("Enter lot area: ")
    )

    # Feature Engineering

    house_age = 2010 - year_built

    total_bathrooms = full_bath + (0.5 * half_bath)

    total_area = gr_liv_area + total_bsmt_sf

    # Prepare Input Data

    input_data = {
        "OverallQual": overall_quality,
        "GrLivArea": gr_liv_area,
        "GarageCars": garage_cars,
        "TotalBsmtSF": total_bsmt_sf,
        "FullBath": full_bath,
        "HalfBath": half_bath,
        "YearBuilt": year_built,
        "BedroomAbvGr": bedroom_abvgr,
        "LotArea": lot_area,
        "HouseAge": house_age,
        "TotalBathrooms": total_bathrooms,
        "TotalArea": total_area
    }

    input_df = pd.DataFrame([input_data])

    # Match model training columns exactly

    model_features = list(model.feature_names_in_)

    input_df = input_df[model_features]

    # Predict House Price

    predicted_price = model.predict(input_df)

    print("\n========== PREDICTION RESULT ==========")

    print(
        "Estimated House Price: ₹",
        round(predicted_price[0], 2)
    )

except ValueError:
    print("\nPlease enter valid numeric values.")

print("\nHOUSE PRICE PREDICTION COMPLETED!")
import streamlit as st
import pandas as pd
import joblib
import os

# PAGE CONFIGURATION

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# LOAD MODEL

MODEL_PATH = "models/best_house_price_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Run day9.py first.")
    st.stop()

model = joblib.load(MODEL_PATH)

# CUSTOM CSS

st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}

h1 {
    color: #1f4e79;
}

.stButton > button {
    background-color: #1f77b4;
    color: white;
    border-radius: 8px;
    height: 45px;
    width: 100%;
}

</style>
""", unsafe_allow_html=True)


# SIDEBAR

st.sidebar.title("🏠 House Price App")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Prediction", "About"]
)


# HOME PAGE

if page == "Home":

    st.title("🏠 House Price Prediction System")

    st.subheader(
        "Machine Learning Based House Price Estimation"
    )

    st.write(
        "This application predicts house prices using "
        "a trained Random Forest Machine Learning model."
    )

    st.image(
        "https://images.unsplash.com/photo-1564013799919-ab600027ffc6",
        caption="Modern House",
        use_container_width=True
    )

    st.info(
        "Navigate to the Prediction page to estimate a house price."
    )


# PREDICTION PAGE

elif page == "Prediction":

    st.title("House Price Prediction")

    st.write("Enter your house details below.")

    col1, col2, col3 = st.columns(3)

    with col1:

        overall_quality = st.number_input(
            "House Quality (1-10)",
            min_value=1,
            max_value=10,
            value=7
        )

        living_area = st.number_input(
            "Living Area (sq ft)",
            min_value=100,
            value=1500
        )

        garage_cars = st.number_input(
            "Garage Capacity",
            min_value=0,
            max_value=5,
            value=2
        )

        basement_area = st.number_input(
            "Basement Area",
            min_value=0,
            value=800
        )

    with col2:

        full_bath = st.number_input(
            "Full Bathrooms",
            min_value=0,
            max_value=10,
            value=2
        )

        half_bath = st.number_input(
            "Half Bathrooms",
            min_value=0,
            max_value=10,
            value=1
        )

        bedrooms = st.number_input(
            "Bedrooms",
            min_value=0,
            max_value=15,
            value=3
        )

    with col3:

        year_built = st.number_input(
            "Construction Year",
            min_value=1800,
            max_value=2010,
            value=2005
        )

        lot_area = st.number_input(
            "Lot Area",
            min_value=100,
            value=8000
        )

    if st.button("Predict House Price"):

        house_age = 2010 - year_built

        total_bathrooms = full_bath + (0.5 * half_bath)

        total_area = living_area + basement_area

        input_data = pd.DataFrame([{
            "OverallQual": overall_quality,
            "GrLivArea": living_area,
            "GarageCars": garage_cars,
            "TotalBsmtSF": basement_area,
            "FullBath": full_bath,
            "HalfBath": half_bath,
            "YearBuilt": year_built,
            "BedroomAbvGr": bedrooms,
            "LotArea": lot_area,
            "HouseAge": house_age,
            "TotalBathrooms": total_bathrooms,
            "TotalArea": total_area
        }])

        prediction = model.predict(input_data)[0]

        st.success("Prediction Completed!")

        st.metric(
            "Estimated House Price",
            f"${prediction:,.2f}"
        )

        st.write("House Details:")
        st.dataframe(input_data)


# ABOUT PAGE

elif page == "About":

    st.title("About This Project")

    st.write("""
    Project Name: House Price Prediction

    Technology Used:
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Random Forest Regression
    - Streamlit
    - Joblib

    Machine Learning Algorithm:
    Random Forest Regression

    Dataset:
    Kaggle House Prices Dataset
    """)

    st.success("House Price Prediction Project")
    import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# PAGE CONFIGURATION

st.set_page_config(
    page_title="House Price Analysis",
    page_icon="📊",
    layout="wide"
)

# LOAD DATASET

df = pd.read_csv("Dataset/feature_engineered_data.csv")

# TITLE

st.title("📊 House Price Data Analysis")

st.write(
    "Explore house prices and understand important features."
)

# DATASET INFORMATION

st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Houses", len(df))

with col2:
    st.metric(
        "Average House Price",
        f"${df['SalePrice'].mean():,.0f}"
    )

with col3:
    st.metric(
        "Maximum House Price",
        f"${df['SalePrice'].max():,.0f}"
    )

st.divider()

# DISPLAY DATA

st.subheader("House Dataset")

st.dataframe(df.head(20), use_container_width=True)

# HISTOGRAM

st.subheader("1. House Price Distribution")

fig1, ax1 = plt.subplots()

sns.histplot(
    df["SalePrice"],
    kde=True,
    ax=ax1
)

ax1.set_title("Distribution of House Prices")

st.pyplot(fig1)

# SCATTER PLOT

st.subheader("2. Living Area vs House Price")

fig2, ax2 = plt.subplots()

sns.scatterplot(
    data=df,
    x="GrLivArea",
    y="SalePrice",
    ax=ax2
)

ax2.set_title("Living Area vs House Price")

st.pyplot(fig2)

# BAR CHART

st.subheader("3. Average Price by House Quality")

quality_price = df.groupby(
    "OverallQual"
)["SalePrice"].mean()

fig3, ax3 = plt.subplots()

quality_price.plot(
    kind="bar",
    ax=ax3
)

ax3.set_title("Average House Price by Quality")

ax3.set_xlabel("House Quality")

ax3.set_ylabel("Average Price")

st.pyplot(fig3)

# CORRELATION HEATMAP

st.subheader("4. Correlation Heatmap")

correlation = df.corr(numeric_only=True)

fig4, ax4 = plt.subplots(figsize=(12, 8))

sns.heatmap(
    correlation,
    cmap="coolwarm",
    ax=ax4
)

ax4.set_title("House Price Correlation")

st.pyplot(fig4)

# CONCLUSION

st.subheader("Analysis Conclusion")

st.write("""
1. House prices vary across different houses.
2. Living area can influence house prices.
3. Overall house quality is an important feature.
4. Correlation helps us understand relationships between numerical features.
""")

st.success("DAY 13 COMPLETED SUCCESSFULLY!")