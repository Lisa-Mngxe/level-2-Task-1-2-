import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    roc_auc_score
)

from sklearn.preprocessing import label_binarize



# 1. IMPORTING THE DATASET

df = pd.read_csv("1) iris(1).csv")

print("First 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nDataset information:")
df.info()

print("\nDescriptive statistics:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicates:", df.duplicated().sum())



# 2. REMOVING DUPLICATES

if df.duplicated().sum() > 0:
    df = df.drop_duplicates()
    print("\nDuplicates have been removed.")
else:
    print("\nNo duplicates found.")

# 3. CHECKING THE SPECIES

print("\nSpecies/classes in the dataset:")
print(df["species"].unique())

print("\nNumber of observations in each species:")
print(df["species"].value_counts())

# 4. DEFINING FEATURES (X) AND TARGET (y)

# X contains the independent/predictor variables
X = df.drop("species", axis=1)

# y contains the categorical variable we want to predict
y = df["species"]

# 5. ENCODING THE TARGET VARIABLE:
# Convert the species names into numerical values
# Example:
# setosa -> 0
# versicolor -> 1
# virginica -> 2

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)

print("\nEncoded species:")
print(label_encoder.classes_)

# 6. SPLITTING THE DATA INTO TRAINING AND TESTING SETS

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print("\nTraining set size:", X_train.shape)
print("Testing set size:", X_test.shape)

# 7. FEATURE SCALING:
# StandardScaler standardises the numerical features.
# This is especially important for Logistic Regression and SVM.

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

# 8. LOGISTIC REGRESSION

logistic_model = LogisticRegression(
    max_iter=200,
    random_state=42
)

# Train the model
logistic_model.fit(X_train_scaled, y_train)

# Make predictions
logistic_pred = logistic_model.predict(X_test_scaled)

# Get prediction probabilities for ROC curve
logistic_prob = logistic_model.predict_proba(X_test_scaled)


# Evaluate Logistic Regression
logistic_accuracy = accuracy_score(y_test, logistic_pred)

logistic_precision = precision_score(
    y_test,
    logistic_pred,
    average="weighted"
)

logistic_recall = recall_score(
    y_test,
    logistic_pred,
    average="weighted"
)

print("\n========================================")
print("LOGISTIC REGRESSION RESULTS")
print("========================================")

print("Accuracy:", logistic_accuracy)
print("Precision:", logistic_precision)
print("Recall:", logistic_recall)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        logistic_pred,
        target_names=label_encoder.classes_
    )
)

# 9. DECISION TREE CLASSIFIER

decision_tree_model = DecisionTreeClassifier(
    random_state=42
)

# Train the model
decision_tree_model.fit(X_train, y_train)

# Make predictions
tree_pred = decision_tree_model.predict(X_test)

# Get probabilities for ROC curve
tree_prob = decision_tree_model.predict_proba(X_test)


# Evaluate Decision Tree
tree_accuracy = accuracy_score(y_test, tree_pred)

tree_precision = precision_score(
    y_test,
    tree_pred,
    average="weighted"
)

tree_recall = recall_score(
    y_test,
    tree_pred,
    average="weighted"
)

print("\n========================================")
print("DECISION TREE RESULTS")
print("========================================")

print("Accuracy:", tree_accuracy)
print("Precision:", tree_precision)
print("Recall:", tree_recall)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        tree_pred,
        target_names=label_encoder.classes_
    )
)

# 10. RANDOM FOREST CLASSIFIER

random_forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the model
random_forest_model.fit(X_train, y_train)

# Make predictions
forest_pred = random_forest_model.predict(X_test)

# Get probabilities for ROC curve
forest_prob = random_forest_model.predict_proba(X_test)


# Evaluate Random Forest
forest_accuracy = accuracy_score(y_test, forest_pred)

forest_precision = precision_score(
    y_test,
    forest_pred,
    average="weighted"
)

forest_recall = recall_score(
    y_test,
    forest_pred,
    average="weighted"
)

print("\n========================================")
print("RANDOM FOREST RESULTS")
print("========================================")

print("Accuracy:", forest_accuracy)
print("Precision:", forest_precision)
print("Recall:", forest_recall)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        forest_pred,
        target_names=label_encoder.classes_
    )
)
# 11. SUPPORT VECTOR MACHINE (SVM)

svm_model = SVC(
    probability=True,
    random_state=42
)

# Train the SVM model using scaled data
svm_model.fit(X_train_scaled, y_train)

# Make predictions
svm_pred = svm_model.predict(X_test_scaled)

# Get probabilities for ROC curve
svm_prob = svm_model.predict_proba(X_test_scaled)


# Evaluate SVM
svm_accuracy = accuracy_score(y_test, svm_pred)

svm_precision = precision_score(
    y_test,
    svm_pred,
    average="weighted"
)

svm_recall = recall_score(
    y_test,
    svm_pred,
    average="weighted"
)

print("\n========================================")
print("SVM RESULTS")
print("========================================")

print("Accuracy:", svm_accuracy)
print("Precision:", svm_precision)
print("Recall:", svm_recall)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        svm_pred,
        target_names=label_encoder.classes_
    )
)

# 12. COMPARING ALL MODELS

results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "SVM"
    ],
    "Accuracy": [
        logistic_accuracy,
        tree_accuracy,
        forest_accuracy,
        svm_accuracy
    ],
    "Precision": [
        logistic_precision,
        tree_precision,
        forest_precision,
        svm_precision
    ],
    "Recall": [
        logistic_recall,
        tree_recall,
        forest_recall,
        svm_recall
    ]
})

print("\n========================================")
print("MODEL PERFORMANCE COMPARISON")
print("========================================")

print(results)

# 13. IDENTIFYING THE BEST MODEL

best_model = results.loc[
    results["Accuracy"].idxmax(),
    "Model"
]

best_accuracy = results["Accuracy"].max()

print("\n========================================")
print("BEST MODEL")
print("========================================")

print("Best model:", best_model)
print("Accuracy:", best_accuracy)


# 14. CONFUSION MATRIX - LOGISTIC REGRESSION

cm_logistic = confusion_matrix(
    y_test,
    logistic_pred
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_logistic,
    display_labels=label_encoder.classes_
)

disp.plot()

plt.title("Logistic Regression Confusion Matrix")
plt.tight_layout()
plt.show()

# 15. CONFUSION MATRIX - DECISION TREE

cm_tree = confusion_matrix(
    y_test,
    tree_pred
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_tree,
    display_labels=label_encoder.classes_
)

disp.plot()

plt.title("Decision Tree Confusion Matrix")
plt.tight_layout()
plt.show()

# 16. CONFUSION MATRIX - RANDOM FOREST

cm_forest = confusion_matrix(
    y_test,
    forest_pred
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_forest,
    display_labels=label_encoder.classes_
)

disp.plot()

plt.title("Random Forest Confusion Matrix")
plt.tight_layout()
plt.show()

# 17. CONFUSION MATRIX - SVM

cm_svm = confusion_matrix(
    y_test,
    svm_pred
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_svm,
    display_labels=label_encoder.classes_
)

disp.plot()

plt.title("SVM Confusion Matrix")
plt.tight_layout()
plt.show()

# 18. ROC CURVE AND AUC:
# Convert the test labels into binary form.
# This is necessary because Iris has 3 classes.

y_test_binary = label_binarize(
    y_test,
    classes=[0, 1, 2]
)

# Calculate ROC AUC for each model using a
# one-vs-rest approach.

logistic_auc = roc_auc_score(
    y_test_binary,
    logistic_prob,
    multi_class="ovr",
    average="macro"
)

tree_auc = roc_auc_score(
    y_test_binary,
    tree_prob,
    multi_class="ovr",
    average="macro"
)

forest_auc = roc_auc_score(
    y_test_binary,
    forest_prob,
    multi_class="ovr",
    average="macro"
)

svm_auc = roc_auc_score(
    y_test_binary,
    svm_prob,
    multi_class="ovr",
    average="macro"
)

print("\n========================================")
print("ROC AUC RESULTS")
print("========================================")

print("Logistic Regression AUC:", logistic_auc)
print("Decision Tree AUC:", tree_auc)
print("Random Forest AUC:", forest_auc)
print("SVM AUC:", svm_auc)

# 19. ROC CURVES FOR EACH CLASS

plt.figure(figsize=(8, 6))

# Logistic Regression ROC curves
for i in range(3):
    fpr, tpr, _ = roc_curve(
        y_test_binary[:, i],
        logistic_prob[:, i]
    )

    plt.plot(
        fpr,
        tpr,
        label=f"Logistic - {label_encoder.classes_[i]}"
    )

# Random Forest ROC curves
for i in range(3):
    fpr, tpr, _ = roc_curve(
        y_test_binary[:, i],
        forest_prob[:, i]
    )

    plt.plot(
        fpr,
        tpr,
        linestyle="--",
        label=f"Random Forest - {label_encoder.classes_[i]}"
    )

# Random guessing line
plt.plot(
    [0, 1],
    [0, 1],
    linestyle=":"
)

plt.title("ROC Curves: Logistic Regression vs Random Forest")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()

plt.tight_layout()
plt.show()

# 20. ADDING AUC TO THE MODEL COMPARISON

results["ROC AUC"] = [
    logistic_auc,
    tree_auc,
    forest_auc,
    svm_auc
]

print("\n========================================")
print("FINAL MODEL COMPARISON")
print("========================================")

print(results)

# 21. VISUALISING MODEL ACCURACY

plt.figure(figsize=(9, 5))

plt.bar(
    results["Model"],
    results["Accuracy"]
)

plt.title("Accuracy Comparison of Classification Models")
plt.xlabel("Model")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

plt.xticks(rotation=20)

plt.tight_layout()
plt.show()

# 22. RANDOM FOREST FEATURE IMPORTANCE

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": random_forest_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n========================================")
print("RANDOM FOREST FEATURE IMPORTANCE")
print("========================================")

print(feature_importance)


# Plot feature importance
plt.figure(figsize=(8, 5))

plt.bar(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Feature")
plt.ylabel("Importance")

plt.tight_layout()
plt.show()