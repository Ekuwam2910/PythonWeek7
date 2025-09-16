# Iris Data Analysis Project
# ==========================
# Tasks:
# 1. Load and Explore the Dataset
# 2. Basic Data Analysis
# 3. Data Visualization

# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris


# Task 1: Load and Explore Dataset

try:
    # Load the Iris dataset directly from sklearn
    iris = load_iris()
    # Convert the dataset into a pandas DataFrame
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    # Add the species column by mapping target values to species names
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

    print("✅ Dataset loaded successfully!")

except Exception as e:
    # Print an error message if dataset fails to load
    print("❌ Error loading dataset:", e)

# Display the first 5 rows to inspect the dataset
print("\nFirst 5 rows of dataset:")
print(df.head())

# Display dataset structure and datatypes
print("\nDataset Info:")
print(df.info())

# Check for missing values in the dataset
print("\nMissing Values per Column:")
print(df.isnull().sum())

# Drop missing values if any exist (Iris dataset has none)
df = df.dropna()


# Task 2: Basic Data Analysis


# Compute basic statistics (mean, std, min, max, etc.)
print("\nBasic Statistics:")
print(df.describe())

# Group the dataset by species and compute mean of numerical columns
group_means = df.groupby("species").mean()
print("\nMean values grouped by species:")
print(group_means)

# Observations and insights
print("\nInteresting Findings:")
print("- Setosa species generally have smaller petal length/width.")
print("- Virginica species have the largest measurements overall.")
print("- Versicolor lies between Setosa and Virginica for most features.")


# Task 3: Data Visualization

# Set seaborn style for cleaner plots
sns.set(style="whitegrid")

# 1. Line chart to show trends across sample index
plt.figure(figsize=(8,5))
plt.plot(df['sepal length (cm)'], label="Sepal Length")  # Plot sepal length
plt.plot(df['petal length (cm)'], label="Petal Length")  # Plot petal length
plt.title("Line Chart: Sepal vs Petal Length Trend")
plt.xlabel("Sample Index")
plt.ylabel("Length (cm)")
plt.legend()  # Add legend for clarity
plt.show()

# 2. Bar chart to compare average petal length per species
plt.figure(figsize=(7,5))
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None, palette="viridis")
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram to visualize distribution of sepal width
plt.figure(figsize=(7,5))
plt.hist(df["sepal width (cm)"], bins=15, color="skyblue", edgecolor="black")
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot to visualize relationship between sepal length and petal length
plt.figure(figsize=(7,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="deep")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")  # Add legend with title
plt.show()
