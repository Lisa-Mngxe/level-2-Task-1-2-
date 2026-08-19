# Machine Learning – Level 2 Tasks

## Project Overview

This repository contains my **Level 2 Machine Learning tasks**, completed as part of my machine learning internship/project work.

The project focuses on applying supervised machine learning techniques to both **regression** and **classification** problems. The tasks involve data preprocessing, model training, evaluation, and comparison of different machine learning algorithms.

---

## Project Structure

```text
level-2-Task-1-2-/
│
├── 1) iris(1).csv
├── 4) house Prediction Data Set.csv
│
├── level 2 (task 1) .py
├── level 2 (task 2).py
│
└── README.md
```

---

# Task 1 – Regression

## Objective

The objective of Task 1 is to build and evaluate machine learning regression models using a house prediction dataset.

The task demonstrates how machine learning can be used to predict a continuous numerical value based on input features.

## Dataset

**Dataset:** `4) house Prediction Data Set.csv`

The dataset contains information related to houses and their characteristics, which can be used to predict house prices.

##  Data Preprocessing

The following preprocessing steps were performed:

* Loaded the dataset using Pandas.
* Inspected the dataset using `.head()`, `.info()`, `.describe()`, and `.isnull()`.
* Checked for missing values.
* Prepared the features and target variable.
* Split the data into training and testing sets.

## Machine Learning Models

The following regression algorithms were implemented:

* **Linear Regression**
* **Decision Tree Regression**
* **Random Forest Regression**

These models were trained using the training data and then used to make predictions on the testing data.

## Model Evaluation

The regression models were evaluated using:

* **Mean Squared Error (MSE)**
* **R² Score**

These metrics were used to compare how accurately each model predicted the target variable.

---

# Task 2 – Classification

## Objective

The objective of Task 2 is to build machine learning classification models that can predict the class of observations in the Iris dataset.

## Dataset

**Dataset:** `1) iris(1).csv`

The Iris dataset contains measurements of iris flowers, including:

* Sepal Length
* Sepal Width
* Petal Length
* Petal Width
* Species

The target variable represents the species of the iris flower.

## Data Preprocessing

The following preprocessing steps were performed:

* Loaded the dataset using Pandas.
* Inspected the dataset structure and statistics.
* Checked for missing values.
* Encoded the categorical target variable.
* Split the dataset into training and testing sets.
* Standardized the numerical features where required.

## Machine Learning Models

The following classification algorithms were implemented:

* **Logistic Regression**
* **Decision Tree Classifier**
* **Random Forest Classifier**
* **Support Vector Machine (SVM)**

Each model was trained using the training dataset and evaluated using the testing dataset.

## Model Evaluation

The classification models were evaluated using:

* **Accuracy**
* **Precision**
* **Recall**
* **Classification Report**
* **Confusion Matrix**

The results allow the performance of the different classification algorithms to be compared.

---

# Technologies Used

* **Python**
* **Pandas** – Data manipulation and analysis
* **Matplotlib** – Data visualization
* **Scikit-learn** – Machine learning algorithms and evaluation metrics

---

# How to Run the Project

## 1. Clone the repository

```bash
git clone https://github.com/Lisa-Mngxe/level-2-Task-1-2-.git
```

## 2. Navigate to the project folder

```bash
cd level-2-Task-1-2-
```

## 3. Install the required libraries

```bash
pip install pandas matplotlib scikit-learn
```

## 4. Run Task 1

```bash
python "level 2 (task 1) .py"
```

## 5. Run Task 2

```bash
python "level 2 (task 2).py"
```

---

# Learning Outcomes

Through these tasks, I gained practical experience in:

* Loading and exploring datasets using Python.
* Performing basic data preprocessing.
* Splitting datasets into training and testing sets.
* Encoding categorical variables.
* Feature scaling and normalization.
* Training supervised machine learning models.
* Comparing different machine learning algorithms.
* Evaluating classification and regression models.
* Interpreting model performance using evaluation metrics.
* Using Python libraries such as Pandas, Matplotlib, and Scikit-learn.

---

# Conclusion

This project demonstrates the application of several supervised machine learning algorithms to both **regression and classification problems**.

Task 1 focuses on predicting continuous values using regression models, while Task 2 focuses on predicting categorical classes using classification models.

Comparing multiple algorithms provides a better understanding of how different machine learning models perform on different types of problems.

---

## Author

**Lisakhanya Owethu Mngxe**

GitHub: **Lisa-Mngxe**

---

## License

This project was created for **educational and internship purposes**.
