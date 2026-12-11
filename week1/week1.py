# ============================================================
# CYNARIS AI/ML INTERNSHIP
# WEEK 1: FOUNDATION
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# ============================================================
# DAY 1: NUMPY FUNDAMENTALS
# ============================================================

print("\n========== DAY 1: NUMPY FUNDAMENTALS ==========\n")

# Creating NumPy arrays
marks = np.array([85, 90, 78, 92, 88])

print("Marks:", marks)

# Array operations
print("Addition:", marks + 5)
print("Subtraction:", marks - 5)
print("Multiplication:", marks * 2)
print("Division:", marks / 2)

# Statistical operations
print("Mean:", np.mean(marks))
print("Maximum:", np.max(marks))
print("Minimum:", np.min(marks))
print("Standard Deviation:", np.std(marks))
print("Sum:", np.sum(marks))

# Reshaping an array
numbers = np.array([1, 2, 3, 4, 5, 6])
matrix = numbers.reshape(2, 3)

print("\nReshaped Array:\n", matrix)


# ============================================================
# DAY 2: PANDAS FOR DATA MANIPULATION
# ============================================================

print("\n========== DAY 2: PANDAS ==========\n")

# Creating a DataFrame
data = {
    "Name": ["Anu", "Ravi", "Priya", "Kiran", "Meena",
             "Arun", "Divya", "Rahul", "Sneha", "Manoj"],

    "Age": [20, 21, 19, 22, 20, 21, 19, 23, 20, 22],

    "Marks": [85, 90, 78, 92, 88, 75, 95, 80, 89, 70],

    "Department": ["BCA", "BCA", "BBA", "BCA", "BBA",
                   "BCA", "BBA", "BCA", "BBA", "BCA"]
}

df = pd.DataFrame(data)

print("Original Dataset:\n", df)

# Selecting columns
print("\nStudent Names:\n", df["Name"])

# Filtering records
print("\nStudents scoring above 85:\n",
      df[df["Marks"] > 85])

# Sorting records
print("\nStudents sorted by marks:\n",
      df.sort_values(by="Marks", ascending=False))

# Grouping data
print("\nDepartment-wise Average Marks:\n",
      df.groupby("Department")["Marks"].mean())

# Adding a new column
df["Result"] = np.where(df["Marks"] >= 40, "Pass", "Fail")

print("\nUpdated Dataset:\n", df)

# Saving dataset
Path("data").mkdir(exist_ok=True)
df.to_csv("data/students.csv", index=False)

print("\nDataset saved successfully!")


# ============================================================
# DAY 3: DATA LOADING, CLEANING & INSPECTION
# ============================================================

print("\n========== DAY 3: DATA CLEANING ==========\n")

# Loading CSV file
df = pd.read_csv("data/students.csv")

# Inspecting dataset
print("First 5 Rows:\n", df.head())

print("\nLast 5 Rows:\n", df.tail())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:\n", df.describe())

print("\nMissing Values:\n", df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

# Handling missing values
df["Marks"] = df["Marks"].fillna(df["Marks"].mean())

# Removing duplicate records
df = df.drop_duplicates()

# Removing unnecessary spaces from text columns
df["Name"] = df["Name"].str.strip()

print("\nCleaned Dataset:\n", df)

# Saving cleaned dataset
df.to_csv("data/cleaned_students.csv", index=False)

print("\nCleaned dataset saved successfully!")


# ============================================================
# DAY 4: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

print("\n========== DAY 4: EXPLORATORY DATA ANALYSIS ==========\n")

# Basic information
print("Dataset Shape:", df.shape)

print("\nColumn Names:", df.columns.tolist())

print("\nData Types:\n", df.dtypes)

# Statistical analysis
print("\nAverage Marks:", df["Marks"].mean())

print("Highest Marks:", df["Marks"].max())

print("Lowest Marks:", df["Marks"].min())

print("Median Marks:", df["Marks"].median())

# Department-wise analysis
print("\nDepartment-wise Statistics:\n",
      df.groupby("Department")["Marks"].agg(
          ["mean", "max", "min", "count"]
      ))

# Result distribution
print("\nPass/Fail Count:\n", df["Result"].value_counts())

# Correlation
print("\nCorrelation:\n",
      df[["Age", "Marks"]].corr())


# ============================================================
# DAY 5: DATA VISUALISATION
# MATPLOTLIB & SEABORN
# ============================================================

print("\n========== DAY 5: DATA VISUALISATION ==========\n")

sns.set_theme(style="whitegrid")

# 1. Bar Chart
plt.figure(figsize=(8, 5))

plt.bar(df["Name"], df["Marks"])

plt.title("Student Marks")
plt.xlabel("Student Name")
plt.ylabel("Marks")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 2. Histogram
plt.figure(figsize=(8, 5))

plt.hist(df["Marks"], bins=5)

plt.title("Distribution of Student Marks")
plt.xlabel("Marks")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()


# 3. Box Plot
plt.figure(figsize=(8, 5))

sns.boxplot(x=df["Marks"])

plt.title("Student Marks Distribution")
plt.tight_layout()
plt.show()


# 4. Count Plot
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="Department")

plt.title("Number of Students in Each Department")
plt.tight_layout()
plt.show()


# 5. Heatmap
plt.figure(figsize=(8, 5))

sns.heatmap(
    df[["Age", "Marks"]].corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()


print("\n========================================")
print("WEEK 1 COMPLETED SUCCESSFULLY!")
print("========================================")