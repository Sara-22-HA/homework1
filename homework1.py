import pandas as pd
import numpy as np

df = pd.read_csv("car_fuel_efficiency.csv")
print("Columns in dataset:", df.columns)

print("Q1. Pandas version:", pd.__version__)
num_records = len(df)
print("Q2. Number of records:", num_records)
num_fuel_types = df['fuel_type'].nunique()
print("Q3. Number of fuel types:", num_fuel_types)
num_missing_columns = (df.isna().sum() > 0).sum()
print("Q4. Number of columns with missing values:", num_missing_columns)
max_mpg_asia = df[df['origin'] == 'Asia']['fuel_efficiency_mpg'].max()
print("Q5. Max fuel efficiency for Asian cars:", max_mpg_asia)
most_frequent_hp = df['horsepower'].mode()[0]
df['horsepower'] = df['horsepower'].fillna(most_frequent_hp)
median_hp_after = df['horsepower'].median()
print("Q6. Median horsepower after filling missing values:", median_hp_after)
asia_cars = df[df['origin'] == 'Asia']
X = asia_cars[['vehicle_weight', 'model_year']].head(7).to_numpy()
XTX = X.T @ X
XTX_inv = np.linalg.inv(XTX)
y = np.array([1100, 1300, 800, 900, 1000, 1100, 1200])
w = XTX_inv @ X.T @ y
sum_w = w.sum()
print("Q7. Sum of all elements of w:", sum_w)
