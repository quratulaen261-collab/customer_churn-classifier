# Customer Churn Prediction

This project predicts customer churn using machine learning models. Churn prediction helps businesses identify customers likely to leave and take preventive measures to retain them.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Features](#features)
- [Data Preprocessing](#data-preprocessing)
- [Machine Learning Models](#machine-learning-models)
- [Usage](#usage)
- [Results](#results)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## Project Overview

Customer churn occurs when a customer stops using a company's product or service. By predicting churn, businesses can take proactive steps to retain customers and improve revenue.  

This project:
- Cleans and preprocesses the dataset
- Encodes categorical variables
- Scales numerical features
- Trains multiple machine learning models
- Compares model performance

---

## Dataset

The dataset used in this project contains information about customers, including:

- `CustomerID` – Unique identifier for the customer
- `Age` – Customer's age
- `Gender` – Male or Female
- `Tenure` – Number of months the customer has been with the company
- `Usage Frequency` – How often the customer uses the service
- `Support Calls` – Number of support calls made
- `Payment Delay` – Number of late payments
- `Subscription Type` – Type of subscription (e.g., Monthly, Yearly)
- `Contract Length` – Contract duration
- `Total Spend` – Total money spent by the customer
- `Last Interaction` – Days since last interaction
- `Churn` – Target variable (1 if the customer churned, 0 otherwise)

---

## Features

- **Numeric Features:** `Age`, `Tenure`, `Usage Frequency`, `Support Calls`, `Payment Delay`, `Total Spend`, `Last Interaction`
- **Categorical Features:** `Gender`, `Subscription Type`, `Contract Length`
- **Target:** `Churn`

---

## Data Preprocessing

1. Removed duplicate entries.
2. Filled missing values:
   - Numeric columns: mean
   - Categorical columns: mode
3. Encoded categorical features using `LabelEncoder`.
4. Dropped `CustomerID` as it is not relevant for prediction.
5. Scaled features using `StandardScaler`.

---

## Machine Learning Models

The following models are used:

- **Random Forest Classifier**
- **Logistic Regression**
- **Gradient Boosting Classifier**

Models are trained on 70% of the data and tested on 30%.

---
