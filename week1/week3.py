#Week-3 

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes, load_breast_cancer

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    LogisticRegression
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==========================================================
# DAY 1: LINEAR REGRESSION
# ==========================================================

print("\n========== DAY 1: LINEAR REGRESSION ==========")

# Load real-world diabetes dataset
reg_data = load_diabetes()

X_reg = pd.DataFrame(
    reg_data.data,
    columns=reg_data.feature_names
)

y_reg = reg_data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_reg,
    y_reg,
    test_size=0.2,
    random_state=42
)

# Three regression models
regression_models = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(alpha=1.0),

    "Lasso Regression": Lasso(alpha=0.1)
}

regression_results = []

predictions = {}

for name, model in regression_models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    predictions[name] = y_pred

    mse = mean_squared_error(y_test, y_pred)

    rmse = np.sqrt(mse)

    mae = mean_absolute_error(y_test, y_pred)

    r2 = r2_score(y_test, y_pred)

    regression_results.append({
        "Model": name,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2 Score": r2
    })

    print(f"\n{name}")
    print("Coefficients:", model.coef_)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("MAE:", mae)
    print("R2 Score:", r2)


# Compare regression models
regression_df = pd.DataFrame(regression_results)

print("\nREGRESSION MODEL COMPARISON")

print(regression_df.to_string(index=False))

regression_df.to_csv(
    "regression_results.csv",
    index=False
)


# Predicted vs Actual plot
plt.figure(figsize=(8, 5))

plt.scatter(y_test, predictions["Linear Regression"])

plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")

plt.title("Linear Regression: Actual vs Predicted")

plt.savefig("actual_vs_predicted.png")

plt.show()


# Residual plot
residuals = y_test - predictions["Linear Regression"]

plt.figure(figsize=(8, 5))

plt.scatter(predictions["Linear Regression"], residuals)

plt.axhline(y=0, color="red", linestyle="--")

plt.xlabel("Predicted Values")
plt.ylabel("Residuals")

plt.title("Linear Regression Residual Plot")

plt.savefig("residual_plot.png")

plt.show()


# ==========================================================
# DAY 2: LOGISTIC REGRESSION & CLASSIFICATION
# ==========================================================

print("\n========== DAY 2: LOGISTIC REGRESSION ==========")

# Load breast cancer dataset
class_data = load_breast_cancer()

X = pd.DataFrame(
    class_data.data,
    columns=class_data.feature_names
)

y = class_data.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Logistic Regression with scaling
logistic_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=5000))
])

logistic_model.fit(X_train, y_train)

y_pred = logistic_model.predict(X_test)

print("\nLogistic Regression Results")

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Precision:", precision_score(y_test, y_pred))

print("Recall:", recall_score(y_test, y_pred))

print("F1 Score:", f1_score(y_test, y_pred))

print("\nClassification Report")

print(classification_report(
    y_test,
    y_pred,
    target_names=class_data.target_names
))


# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_data.target_names,
    yticklabels=class_data.target_names
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.title("Logistic Regression Confusion Matrix")

plt.savefig("logistic_confusion_matrix.png")

plt.show()


# ==========================================================
# DAY 3: DECISION TREES & RANDOM FORESTS
# ==========================================================

print("\n========== DAY 3: DECISION TREES & RANDOM FORESTS ==========")

tree_model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

tree_model.fit(X_train, y_train)

forest_model.fit(X_train, y_train)

tree_pred = tree_model.predict(X_test)

forest_pred = forest_model.predict(X_test)

print("\nDecision Tree Accuracy:",
      accuracy_score(y_test, tree_pred))

print("Random Forest Accuracy:",
      accuracy_score(y_test, forest_pred))


# Feature Importance
importance = pd.Series(
    forest_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nTop 10 Important Features")

print(importance.head(10))

plt.figure(figsize=(10, 6))

importance.head(10).plot(kind="bar")

plt.title("Random Forest Feature Importance")

plt.xlabel("Features")

plt.ylabel("Importance")

plt.tight_layout()

plt.savefig("feature_importance.png")

plt.show()


# ==========================================================
# DAY 4: SUPPORT VECTOR MACHINE & KNN
# ==========================================================

print("\n========== DAY 4: SVM & KNN ==========")

# SVM
svm_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC(kernel="rbf"))
])

svm_model.fit(X_train, y_train)

svm_pred = svm_model.predict(X_test)


# KNN
knn_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", KNeighborsClassifier(n_neighbors=5))
])

knn_model.fit(X_train, y_train)

knn_pred = knn_model.predict(X_test)


print("\nSVM Accuracy:",
      accuracy_score(y_test, svm_pred))

print("KNN Accuracy:",
      accuracy_score(y_test, knn_pred))


# Compare classification algorithms
classification_models = {
    "Logistic Regression": logistic_model,
    "Decision Tree": tree_model,
    "Random Forest": forest_model,
    "SVM": svm_model,
    "KNN": knn_model
}

classification_results = []

for name, model in classification_models.items():

    pred = model.predict(X_test)

    classification_results.append({

        "Model": name,

        "Accuracy": accuracy_score(y_test, pred),

        "Precision": precision_score(y_test, pred),

        "Recall": recall_score(y_test, pred),

        "F1 Score": f1_score(y_test, pred)

    })


classification_df = pd.DataFrame(classification_results)

print("\nCLASSIFICATION MODEL COMPARISON")

print(classification_df.to_string(index=False))

classification_df.to_csv(
    "classification_results.csv",
    index=False
)


# ==========================================================
# DAY 5: HYPERPARAMETER TUNING
# GRID SEARCH & RANDOM SEARCH
# ==========================================================

print("\n========== DAY 5: HYPERPARAMETER TUNING ==========")

# GridSearchCV for SVM
svm_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC())
])

svm_parameters = {

    "model__C": [0.1, 1, 10],

    "model__kernel": ["linear", "rbf"],

    "model__gamma": ["scale", "auto"]

}

grid_search = GridSearchCV(

    estimator=svm_pipeline,

    param_grid=svm_parameters,

    cv=5,

    scoring="accuracy",

    n_jobs=-1

)

grid_search.fit(X_train, y_train)

print("\nGRID SEARCH RESULTS")

print("Best Parameters:", grid_search.best_params_)

print("Best Cross Validation Accuracy:",
      grid_search.best_score_)

print("Test Accuracy:",
      accuracy_score(
          y_test,
          grid_search.predict(X_test)
      ))


# RandomizedSearchCV for Random Forest
random_parameters = {

    "n_estimators": [50, 100, 150, 200],

    "max_depth": [None, 5, 10, 15],

    "min_samples_split": [2, 5, 10],

    "min_samples_leaf": [1, 2, 4]

}

random_search = RandomizedSearchCV(

    estimator=RandomForestClassifier(
        random_state=42
    ),

    param_distributions=random_parameters,

    n_iter=10,

    cv=5,

    scoring="accuracy",

    random_state=42,

    n_jobs=-1

)

random_search.fit(X_train, y_train)

print("\nRANDOM SEARCH RESULTS")

print("Best Parameters:", random_search.best_params_)

print("Best Cross Validation Accuracy:",
      random_search.best_score_)

print("Test Accuracy:",
      accuracy_score(
          y_test,
          random_search.predict(X_test)
      ))


# ==========================================================
# CROSS VALIDATION
# ==========================================================

print("\n========== CROSS VALIDATION ==========")

cv_scores = cross_val_score(
    forest_model,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("Cross Validation Scores:", cv_scores)

print("Average CV Accuracy:", cv_scores.mean())


# ==========================================================
# FINAL SUMMARY
# ==========================================================

print("\n============================================")

print("WEEK 3 MACHINE LEARNING TASK COMPLETED")

print("============================================")

print("Day 1: Linear, Ridge and Lasso Regression")

print("Day 2: Logistic Regression and Classification")

print("Day 3: Decision Trees and Random Forests")

print("Day 4: SVM and KNN")

print("Day 5: GridSearchCV and RandomizedSearchCV")

print("\nGenerated Files:")

print("1. regression_results.csv")

print("2. classification_results.csv")

print("3. actual_vs_predicted.png")

print("4. residual_plot.png")

print("5. logistic_confusion_matrix.png")

print("6. feature_importance.png")

print("\nWEEK 3 COMPLETED SUCCESSFULLY!")