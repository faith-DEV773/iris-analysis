# iris_analysis.py
# Author: Faith Muthiani
# Purpose: Data exploration, analysis, and visualization of the Iris dataset

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# 1. Load the dataset
# =========================
df = pd.read_csv("iris.csv")  # replace with your dataset path

# =========================
# 2. Explore the data
# =========================
print("📌 First 5 rows of the dataset:")
print(df.head(), "\n")

print("📌 Dataset info:")
print(df.info(), "\n")

print("📌 Missing values per column:")
print(df.isnull().sum(), "\n")

# =========================
# 3. Clean the data
# =========================
df_clean = df.fillna(df.mean(numeric_only=True))  # fill missing numeric values
print("📌 After cleaning, missing values per column:")
print(df_clean.isnull().sum(), "\n")

# =========================
# 4. Basic statistics
# =========================
print("📊 Statistical summary of numerical columns:")
print(df_clean.describe(), "\n")

# =========================
# 5. Grouped analysis
# =========================
grouped = df_clean.groupby("species").mean(numeric_only=True)
print("📊 Mean values by species:")
print(grouped, "\n")

# =========================
# 6. Visualizations
# =========================

# Line chart (simulated trend over "time")
df_clean['time'] = range(1, len(df_clean)+1)
plt.figure(figsize=(8,5))
plt.plot(df_clean['time'], df_clean['sepal_length'], marker='o', linestyle='-', color='blue')
plt.title("Sepal Length Trend Over Time")
plt.xlabel("Time")
plt.ylabel("Sepal Length")
plt.grid(True)
plt.show()

# Bar chart: Average petal length per species
avg_petal = df_clean.groupby("species")["petal_length"].mean().reset_index()
plt.figure(figsize=(6,4))
sns.barplot(x='species', y='petal_length', data=avg_petal, palette="viridis")
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length")
plt.show()

# Histogram: Distribution of Sepal Width
plt.figure(figsize=(6,4))
plt.hist(df_clean['sepal_width'], bins=10, color='skyblue', edgecolor='black')
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width")
plt.ylabel("Frequency")
plt.show()

# Scatter plot: Sepal Length vs Petal Length
plt.figure(figsize=(6,4))
sns.scatterplot(x='sepal_length', y='petal_length', hue='species', data=df_clean, palette="Set1")
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.legend(title="Species")
plt.show()

# =========================
# 7. Observations / Insights
# =========================
print("🔍 Observations:")
print("- Petal length and petal width clearly separate the species.")
print("- Setosa has the smallest petals, Virginica the largest.")
print("- Sepal width tends to be higher in Setosa than other species.")
print("- These patterns suggest petal measurements are strong indicators for species classification.")
