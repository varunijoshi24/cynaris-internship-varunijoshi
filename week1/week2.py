
# ==========================================================
# WEEK 2: COMPLETE FEATURE ENGINEERING & PREPROCESSING
# W2D1 to W2D5
# Dataset: Titanic
# ==========================================================

# 1. IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SklearnPipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import warnings
warnings.filterwarnings("ignore")


# ==========================================================
# W2D1: FEATURE ENGINEERING AND EDA
# ==========================================================

print("\n========== W2D1: EDA ==========")

# Load dataset
df = pd.read_csv(r"C:\Users\venka\Downloads\train (1).csv")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset Shape:")
print(df.shape)


# Distribution analysis
df.select_dtypes(include=np.number).hist(
    figsize=(12, 8)
)

plt.suptitle("Numerical Feature Distributions")
plt.tight_layout()
plt.show()


# Outlier detection
plt.figure(figsize=(10, 5))

sns.boxplot(data=df[["Age", "Fare", "SibSp", "Parch"]])

plt.title("Outlier Detection")
plt.show()


# Correlation analysis
plt.figure(figsize=(10, 7))

sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Feature Correlation")
plt.show()


# Feature Engineering
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

print("\nNew Features:")
print(df[["FamilySize", "IsAlone"]].head())


# ==========================================================
# ENCODING TECHNIQUES
# ==========================================================

print("\n========== ENCODING ==========")

# Label Encoding
label_encoder = LabelEncoder()

df["Sex_Label"] = label_encoder.fit_transform(
    df["Sex"].fillna("Unknown")
)

print("\nLabel Encoding:")
print(df[["Sex", "Sex_Label"]].head())


# One Hot Encoding
onehot = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

onehot_result = onehot.fit_transform(
    df[["Embarked"]].fillna("Unknown")
)

print("\nOne Hot Encoding:")
print(onehot_result[:5])


# Ordinal Encoding
ordinal = OrdinalEncoder(
    categories=[[1, 2, 3]]
)

df["Pclass_Ordinal"] = ordinal.fit_transform(
    df[["Pclass"]]
)

print("\nOrdinal Encoding:")
print(df[["Pclass", "Pclass_Ordinal"]].head())


# ==========================================================
# SCALING TECHNIQUES
# ==========================================================

print("\n========== FEATURE SCALING ==========")

scaling_data = df[["Age", "Fare"]].copy()

scaling_data = SimpleImputer(
    strategy="median"
).fit_transform(scaling_data)

# Standard Scaling
standard_scaler = StandardScaler()

standard_data = standard_scaler.fit_transform(
    scaling_data
)

# MinMax Scaling
minmax_scaler = MinMaxScaler()

minmax_data = minmax_scaler.fit_transform(
    scaling_data
)

# Robust Scaling
robust_scaler = RobustScaler()

robust_data = robust_scaler.fit_transform(
    scaling_data
)

print("\nStandard Scaled Data:")
print(standard_data[:5])

print("\nMinMax Scaled Data:")
print(minmax_data[:5])

print("\nRobust Scaled Data:")
print(robust_data[:5])


# Plot scaling distributions
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0, 0].hist(scaling_data[:, 1], bins=30)
axes[0, 0].set_title("Original Fare")

axes[0, 1].hist(standard_data[:, 1], bins=30)
axes[0, 1].set_title("Standard Scaling")

axes[1, 0].hist(minmax_data[:, 1], bins=30)
axes[1, 0].set_title("MinMax Scaling")

axes[1, 1].hist(robust_data[:, 1], bins=30)
axes[1, 1].set_title("Robust Scaling")

plt.tight_layout()
plt.show()


# ==========================================================
# W2D2: MISSING DATA HANDLING
# ==========================================================

print("\n========== W2D2: MISSING DATA ==========")

print("\nMissing Values Before Handling:")
print(df.isnull().sum())

# Numerical missing values
df["Age"] = df["Age"].fillna(
    df["Age"].median()
)

df["Fare"] = df["Fare"].fillna(
    df["Fare"].median()
)

# Categorical missing values
df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)

print("\nMissing Values After Handling:")
print(df[["Age", "Fare", "Embarked"]].isnull().sum())


# ==========================================================
# W2D3: HANDLING IMBALANCED DATA - SMOTE
# ==========================================================

print("\n========== W2D3: SMOTE ==========")

print("\nOriginal Target Distribution:")
print(df["Survived"].value_counts())

# SMOTE will be applied later inside the
# training pipeline to prevent data leakage.


# ==========================================================
# W2D4: TRAIN TEST SPLIT & CROSS VALIDATION
# ==========================================================

print("\n========== W2D4: TRAIN TEST SPLIT ==========")

# Select features
features = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked",
    "FamilySize",
    "IsAlone"
]

X = df[features]

y = df["Survived"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# ==========================================================
# W2D5: END-TO-END PREPROCESSING PIPELINE
# ==========================================================

print("\n========== W2D5: COMPLETE PIPELINE ==========")

# Numerical and categorical columns
numeric_features = [
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "FamilySize",
    "IsAlone"
]

categorical_features = [
    "Sex",
    "Embarked"
]


# Numerical preprocessing
numeric_pipeline = SklearnPipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)


# Categorical preprocessing
categorical_pipeline = SklearnPipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)


# Combine preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)


# Complete Machine Learning Pipeline
model = ImbPipeline(
    steps=[
        ("preprocessor", preprocessor),

        # Select top 5 features
        ("feature_selection", SelectKBest(
            score_func=f_classif,
            k=5
        )),

        # Handle class imbalance
        ("smote", SMOTE(random_state=42)),

        # Machine Learning Algorithm
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ]
)


# Train model
print("\nTraining Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")


# ==========================================================
# FEATURE SELECTION
# ==========================================================

print("\n========== TOP 5 FEATURES ==========")

feature_names = (
    model.named_steps["preprocessor"]
    .get_feature_names_out()
)

selector = model.named_steps["feature_selection"]

selected_features = feature_names[
    selector.get_support()
]

for feature in selected_features:
    print(feature)


# ==========================================================
# MODEL EVALUATION
# ==========================================================

print("\n========== MODEL EVALUATION ==========")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ==========================================================
# CROSS VALIDATION
# ==========================================================

print("\n========== CROSS VALIDATION ==========")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring="accuracy"
)

print("\nCross Validation Scores:")
print(cv_scores)

print("\nAverage CV Accuracy:")
print(cv_scores.mean() * 100, "%")


# ==========================================================
# FINAL OUTPUT
# ==========================================================

print("\n===================================")
print("WEEK 2 COMPLETE")
print("===================================")

print("W2D1 - EDA and Feature Engineering: Completed")
print("W2D2 - Missing Data Handling: Completed")
print("W2D3 - SMOTE: Completed")
print("W2D4 - Train/Test Split and Cross Validation: Completed")
print("W2D5 - End-to-End Preprocessing Pipeline: Completed")

print("\nTitanic ML Pipeline Executed Successfully!")
