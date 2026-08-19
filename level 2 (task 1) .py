import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_squared_error, r2_score

#importing the data from the csv file
df = pd.read_csv(
    "4) house Prediction Data Set.csv",
    sep=r"\s+",  #indicates that the data is separated by spaces
    header=None  # indicates that the datafile has no headings
)

#Adding Headings
df.columns = [
    "CRIM",
    "ZN",
    "INDUS",
    "CHAS",
    "NOX",
    "RM",
    "AGE",
    "DIS",
    "RAD",
    "TAX",
    "PTRATIO",
    "B",
    "LSTAT",
    "MEDV"
]

#Exploring the dataset

print(df.head())
print(df.shape)
print(df.info())
print(df.describe())
print(df.isnull().sum())
print("Duplicates:", df.duplicated().sum())

X = df.drop("MEDV", axis=1) #Drops the MEDV column making X the remaining columns
y = df["MEDV"] #Y is MEDV and what we are trying to predict

#Splitting the dataset into testing and training sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2, #indicates to use 20% of the data for testing
    random_state=42 #Ensures that the same sample is used
)

#Trains the linear regression model
Linear_model = LinearRegression()
Linear_model.fit(X_train, y_train)

#Making predictions
y_pred = Linear_model.predict(X_test)

# Evaluating the Linear Regression model
mse = mean_squared_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nLinear Regression Results")
print("MSE:", mse)
print("RMSE:", rmse)
print("R²:", r2)


# Comparing actual and predicted values
comparison = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

print("\nActual vs Predicted:")
print(comparison.head(10))

# Comparing training and testing performance
train_r2 = Linear_model.score(X_train, y_train)
test_r2 = Linear_model.score(X_test, y_test)

print("\nTraining R²:", train_r2)
print("Testing R²:", test_r2)

# Create the Decision Tree model
decision_tree_model = DecisionTreeRegressor(
    random_state=42
)

# Train the Decision Tree model
decision_tree_model.fit(X_train, y_train)

# Make predictions using the Decision Tree
decision_tree_pred = decision_tree_model.predict(X_test)


# Evaluate the Decision Tree model
tree_mse = mean_squared_error(y_test, decision_tree_pred)
tree_rmse = mean_squared_error(y_test, decision_tree_pred) ** 0.5
tree_r2 = r2_score(y_test, decision_tree_pred)

print("\nDecision Tree Regression Results")
print("MSE:", tree_mse)
print("RMSE:", tree_rmse)
print("R²:", tree_r2)

# Create the Random Forest model
random_forest_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train the Random Forest model
random_forest_model.fit(X_train, y_train)

# Make predictions using the Random Forest
random_forest_pred = random_forest_model.predict(X_test)


# Evaluate the Random Forest model
forest_mse = mean_squared_error(y_test, random_forest_pred)
forest_rmse = mean_squared_error(y_test, random_forest_pred) ** 0.5
forest_r2 = r2_score(y_test, random_forest_pred)

print("\nRandom Forest Regression Results")
print("MSE:", forest_mse)
print("RMSE:", forest_rmse)
print("R²:", forest_r2)

results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "MSE": [
        mse,
        tree_mse,
        forest_mse
    ],
    "RMSE": [
        rmse,
        tree_rmse,
        forest_rmse
    ],
    "R²": [
        r2,
        tree_r2,
        forest_r2
    ]
})

print("\nModel Performance Comparison")
print(results)

# Decision Tree training and testing R²
tree_train_r2 = decision_tree_model.score(X_train, y_train)
tree_test_r2 = decision_tree_model.score(X_test, y_test)

# Random Forest training and testing R²
forest_train_r2 = random_forest_model.score(X_train, y_train)
forest_test_r2 = random_forest_model.score(X_test, y_test)

training_testing = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "Training R²": [
        train_r2,
        tree_train_r2,
        forest_train_r2
    ],
    "Testing R²": [
        test_r2,
        tree_test_r2,
        forest_test_r2
    ]
})

print("\nTraining vs Testing R²")
print(training_testing)

# The model with the highest R² is considered the best
best_model = results.loc[results["R²"].idxmax(), "Model"]
best_r2 = results["R²"].max()

print("\nBest Model:", best_model)
print("Best R²:", best_r2)


plt.figure(figsize=(8, 5))

plt.bar(
    results["Model"],
    results["R²"]
)

plt.title("R² Comparison of Regression Models")
plt.xlabel("Model")
plt.ylabel("R² Score")
plt.ylim(0, 1)

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.7,
    label="Linear Regression"
)

plt.scatter(
    y_test,
    decision_tree_pred,
    alpha=0.7,
    label="Decision Tree"
)

plt.scatter(
    y_test,
    random_forest_pred,
    alpha=0.7,
    label="Random Forest"
)

# Create a line representing perfect predictions
min_value = min(
    y_test.min(),
    y_pred.min(),
    decision_tree_pred.min(),
    random_forest_pred.min()
)

max_value = max(
    y_test.max(),
    y_pred.max(),
    decision_tree_pred.max(),
    random_forest_pred.max()
)

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--",
    label="Perfect Prediction"
)

plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual MEDV")
plt.ylabel("Predicted MEDV")
plt.legend()

plt.tight_layout()
plt.show()


feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": random_forest_model.feature_importances_
})

# Sort features from most important to least important
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nRandom Forest Feature Importance")
print(feature_importance)


# Plot feature importance
plt.figure(figsize=(10, 6))

plt.bar(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")

plt.xticks(rotation=45)

plt.tight_layout()
plt.show()