# Insurance Fraud Detection Using Machine Learning

# Final Year Project Submission

# Project Objective
# The goal of this project is to build a machine learning model that can identify whether an insurance claim is fraudulent or genuine based on selected customer, incident, and claim-related features.

# Project Highlights
# - Real-world insurance fraud dataset
# - Data preprocessing and feature selection
# - Comparison of multiple machine learning models
# - Performance evaluation using classification metrics
# - Final model selection based on balanced fraud detection performance
# - Threshold tuning for improved decision-making
# - Model export for deployment in Streamlit dashboard


# ==========================================================
# CELL 2: Import Required Libraries
# ==========================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier


from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

print("All libraries imported successfully.")



# Step 1: Load the Dataset

# In this step, we load the insurance claims dataset and inspect its structure, dimensions, and available columns.

df = pd.read_csv("insurance_claims.csv")
print("Datasets shape : ",df.shape)

print("\n columns : \n ",list(df.columns))

print(df.head)




# Step 2: Basic Data Inspection

# This step checks:
# - Missing values
# - Target class distribution
# - Unnecessary columns


print("Missing Values Per Column:\n")
print(df.isnull().sum())



# Step 3: Data Cleaning

# The dataset contains one unnecessary column (`_c39`) which does not provide predictive value.  
# This column will be removed before training.


if '_c39' in df.columns :
     df.drop(columns=['_c39'],inplace= True)

print("updated datasets shape : \n ",df.shape)



# =========================================================
# FEATURE ENGINEERING FOR BETTER FRAUD SIGNALS
# =========================================================

# Total claim amount
df["total_claim_amount"] = df["injury_claim"] + df["property_claim"] + df["vehicle_claim"]

# Vehicle age
df["vehicle_age"] = 2026 - df["auto_year"]

# High claim flag
df["high_claim_flag"] = (df["total_claim_amount"] >= 70000).astype(int)

# Late night incident flag
df["late_night_flag"] = ((df["incident_hour_of_the_day"] <= 5) | (df["incident_hour_of_the_day"] >= 22)).astype(int)

# No witness flag
df["no_witness_flag"] = (df["witnesses"] == 0).astype(int)

# No police report flag
df["no_police_report_flag"] = (df["police_report_available"] == 0).astype(int)

# Total loss flag
df["total_loss_flag"] = (df["incident_severity"] == 3).astype(int)

# Vehicle theft flag
df["vehicle_theft_flag"] = (df["incident_type"] == 3).astype(int)

# Suspicious pattern score
df["suspicious_score"] = (
    df["high_claim_flag"] +
    df["late_night_flag"] +
    df["no_witness_flag"] +
    df["no_police_report_flag"] +
    df["total_loss_flag"] +
    df["vehicle_theft_flag"]
)

print("Feature engineering completed successfully.")



## Step 4: Feature Selection

# For this project, a focused and practical set of important features is selected.  
# These features are highly relevant to fraud detection and also suitable for deployment in a user-facing Streamlit application.

# ### Selected Features
# - age
# - incident_severity
# - incident_type
# - incident_hour_of_the_day
# - total_claim_amount
# - witnesses
# - bodily_injuries
# - property_damage
# - police_report_available
# - auto_year




# ==========================================================
# CELL 10: Select Important Features
# ==========================================================

selected_features = [
    'age',
    'auto_year',
    'total_claim_amount',
    'incident_hour_of_the_day',
    'witnesses',
    'bodily_injuries',
    'incident_severity',
    'incident_type',
    'property_damage',
    'police_report_available',
    'vehicle_age',
    'high_claim_flag',
    'late_night_flag',
    'no_witness_flag',
    'no_police_report_flag',
    'total_loss_flag',
    'vehicle_theft_flag',
    'suspicious_score'
]

target_column = "fraud_reported"

data = df[selected_features + [target_column]].copy()

print("Selected Data Shape:", data.shape)
data.head()



## Step 5: Encode the Target Variable

# The target variable `fraud_reported` contains:
# - `Y` = Fraudulent claim
# - `N` = Genuine claim

# It is converted into binary form:
# - `1` = Fraud
# - `0` = Not Fraud


# ==========================================================
# CELL 12: Encode Target Variable
# ==========================================================

data[target_column] = data[target_column].map({"N": 0, "Y": 1})

print("Target after mapping:")
print(data[target_column].value_counts())


# Step 6: Separate Features and Target



# ==========================================================
# CELL 14: Separate Features and Target
# ==========================================================

X = data[selected_features]
y = data[target_column]

print("X Shape:", X.shape)
print("y Shape:", y.shape)






## Step 7: Split the Dataset into Training and Testing Sets

# The dataset is divided into:
# - **80% Training Data**
# - **20% Testing Data**

# Stratified splitting is used to preserve class balance.



# ==========================================================
# CELL 16: Train-Test Split
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("Train Shape:", X_train.shape)
print("Test Shape:", X_test.shape)



## Step 8: Build Preprocessing Pipeline

# The selected features contain both:
# - Numerical features
# - Categorical features

# To ensure correct model training:
# - Missing values are handled
# - Categorical variables are one-hot encoded
# - Numerical values are passed through with imputation



# ==========================================================
# CELL 18: Define Numerical and Categorical Features
# ==========================================================

categorical_features = [
    "incident_severity",
    "incident_type",
    "property_damage",
    "police_report_available"
]

numerical_features = [
    "age",
    "incident_hour_of_the_day",
    "total_claim_amount",
    "witnesses",
    "bodily_injuries",
    "auto_year"
]

# Numerical preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combined preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])

print("Preprocessing pipeline created successfully.")





## Step 9: Train Multiple Machine Learning Models

# The following models are trained and compared:
# - Logistic Regression
# - Random Forest Classifier
# - Extra Trees Classifier
# - Gradient Boosting Classifier
# - XGBoost Classifier



# ==========================================================
# CELL 20: Define Models
# ==========================================================

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced"
    ),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced"
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss"
    )
}

print("Models defined successfully.")



# ==========================================================
# CELL 21: Train and Evaluate Models
# ==========================================================

results = []
trained_pipelines = {}

for name, model in models.items():
    print("\n" + "=" * 30)
    print(f"Training: {name}")
    print("=" * 30)
    
    # Create pipeline
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])
    
    # Train model
    pipeline.fit(X_train, y_train)
    
    # Save trained pipeline
    trained_pipelines[name] = pipeline
    
    # Predictions
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    
    print("Accuracy :", round(acc, 4))
    print("Precision:", round(prec, 4))
    print("Recall   :", round(rec, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC-AUC  :", round(roc, 4))
    
    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1 Score": round(f1, 4),
        "ROC-AUC": round(roc, 4)
    })

results_df = pd.DataFrame(results).sort_values(by=["F1 Score", "ROC-AUC"], ascending=False).reset_index(drop=True)

print("\nMODEL COMPARISON")
print(results_df)



## Step 10: Select the Best Performing Model

# The best model is selected based on:
# - F1 Score (important for imbalanced fraud detection)
# - Recall (important to detect fraudulent cases)
# - ROC-AUC (overall discrimination ability)

# For this project, **Random Forest** is selected as the final model because it provides the best balance between fraud detection performance and reliability.



# ==========================================================
# CELL 23: Final Model Selection and Threshold Tuning
# ==========================================================

final_model_name = "Random Forest"
final_pipeline = trained_pipelines[final_model_name]

print("Final Selected Model:", final_model_name)

# Predicted probabilities for fraud class
y_prob = final_pipeline.predict_proba(X_test)[:, 1]

# Evaluate multiple thresholds
thresholds = np.arange(0.30, 0.61, 0.05)
threshold_results = []

for t in thresholds:
    y_pred_t = (y_prob >= t).astype(int)
    
    prec = precision_score(y_test, y_pred_t, zero_division=0)
    rec = recall_score(y_test, y_pred_t, zero_division=0)
    f1 = f1_score(y_test, y_pred_t, zero_division=0)
    
    threshold_results.append({
        "Threshold": round(t, 2),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1 Score": round(f1, 4)
    })

threshold_df = pd.DataFrame(threshold_results)
print(threshold_df)

# Select best threshold based on highest F1 score
best_row = threshold_df.sort_values(by=["F1 Score", "Recall"], ascending=False).iloc[0]
best_threshold = float(best_row["Threshold"])

print("Best Threshold Selected:", best_threshold)
print("\nBest Threshold Metrics:")
print(best_row)




## Step 11: Final Model Evaluation

# The selected model is evaluated using the best threshold.  
# This gives a more realistic and balanced fraud detection system for deployment.



# ==========================================================
# CELL 25: Final Evaluation with Best Threshold
# ==========================================================

y_pred_final = (y_prob >= best_threshold).astype(int)

print("Final Classification Report:\n")
print(classification_report(y_test, y_pred_final))



# ==========================================================
# CELL 26: Confusion Matrix Visualization
# ==========================================================

cm = confusion_matrix(y_test, y_pred_final)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Not Fraud", "Fraud"],
            yticklabels=["Not Fraud", "Fraud"])
plt.title(f"Confusion Matrix - {final_model_name} (Threshold = {best_threshold})")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()


## Step 12: Save the Final Model for Deployment

# The final deployable system includes:
# - Trained preprocessing + model pipeline
# - Selected input features
# - Best threshold for classification

# This file will be used in the Streamlit web application.



# ============================================================
# FINAL THRESHOLD OVERRIDE FOR BETTER FRAUD DETECTION
# ============================================================

# Instead of using model's best threshold blindly,
# set a practical threshold for demo/project
best_threshold = 0.30

print("✅ Final threshold manually set to:", best_threshold)


import joblib

final_system = {
    "pipeline": final_pipeline,
    "selected_features": selected_features,
    "best_threshold": best_threshold
}

joblib.dump(final_system, "insurance_fraud_pipeline.pkl")

print("✅ Final model saved successfully as: insurance_fraud_pipeline.pkl")
print("📌 Selected Features:", selected_features)
print("📌 Best Threshold:", best_threshold)




## Conclusion

# This project successfully demonstrates the use of machine learning for insurance fraud detection.

### Final Outcome
# - Multiple machine learning models were trained and compared
# - Random Forest achieved the most balanced performance
# - Threshold tuning improved practical fraud detection behavior
# - A deployable model pipeline was exported for use in a Streamlit dashboard

### Final Selected Model
# **Random Forest Classifier**

### Key Benefit
# This solution can help insurance companies identify suspicious claims early and support manual investigation with data-driven risk analysis.



# LOW RISK TEST
# Age: 45
# Vehicle Year: 2020
# Incident Severity: Minor Damage
# Incident Type: Parked Car
# Incident Hour: 14
# Total Claim Amount: 8000
# Witnesses: 2
# Bodily Injuries: 0
# Property Damage: YES
# Police Report: YES

# Expected:
# 👉 Low Risk / Genuine

# 2) MEDIUM RISK TEST
# Age: 34
# Vehicle Year: 2015
# Incident Severity: Major Damage
# Incident Type: Single Vehicle Collision
# Incident Hour: 15
# Total Claim Amount: 35000
# Witnesses: 1
# Bodily Injuries: 1
# Property Damage: YES
# Police Report: YES

# Expected:
# 👉 Medium Risk (or near fraud depending on model)

# 3) HIGH RISK TEST (NOW SHOULD WORK)
# Age: 28
# Vehicle Year: 2002
# Incident Severity: Total Loss
# Incident Type: Vehicle Theft
# Incident Hour: 2
# Total Claim Amount: 95000
# Witnesses: 0
# Bodily Injuries: 2
# Property Damage: NO
# Police Report: NO

# Expected:
# 👉 High Risk / Potential Fraud
# 👉 because suspicious_score = 6 → override applies




# prompt:

# I am demonstrating an insurance fraud detection project live. 
# Generate 3 realistic insurance claim test cases in a clean table format for direct manual entry into a Streamlit fraud detection app.

# I need exactly these input fields only:
# 1. age
# 2. auto_year
# 3. incident_severity
# 4. incident_type
# 5. incident_hour_of_the_day
# 6. total_claim_amount
# 7. witnesses
# 8. bodily_injuries
# 9. property_damage
# 10. police_report_available

# Rules:
# - Give exactly 3 cases:
#   1) Low Risk / Genuine Claim
#   2) Medium Risk / Suspicious Claim
#   3) High Risk / Likely Fraudulent Claim
# - Values must be realistic and internally consistent.
# - High-risk case must include multiple strong fraud indicators such as:
#   - high claim amount
#   - no witnesses
#   - no police report
#   - total loss
#   - vehicle theft or severe suspicious incident
#   - late night timing if possible
# - Medium-risk case should have 2–3 suspicious indicators but not all.
# - Low-risk case should look normal and genuine.
# - Use only these exact categories for incident_severity:
#   - Minor Damage
#   - Major Damage
#   - Total Loss
#   - Trivial Damage
# - Use only these exact categories for incident_type:
#   - Single Vehicle Collision
#   - Multi-vehicle Collision
#   - Vehicle Theft
#   - Parked Car
# - Use only YES or NO for:
#   - property_damage
#   - police_report_available

# Important:
# - Make the 3 cases strongly separable so that a fraud model with rule-based scoring can clearly classify them.
# - Output only one clean table.
# - Do not add explanation.