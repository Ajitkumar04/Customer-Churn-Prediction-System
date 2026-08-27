# Customer Churn Prediction System

## 1. Project Overview

This project develops an end-to-end Machine Learning system to predict whether a customer is likely to leave a subscription-based service.

The project goes beyond training a classification model. It covers the complete ML workflow:

```
Business Problem
       ↓
Data Collection
       ↓
Data Understanding
       ↓
Data Validation
       ↓
Exploratory Data Analysis
       ↓
Data Preprocessing
       ↓
Feature Engineering
       ↓
Model Training
       ↓
Model Comparison
       ↓
Hyperparameter Tuning
       ↓
Model Evaluation
       ↓
Model Explainability
       ↓
FastAPI
       ↓
Docker
       ↓
Deployment
```

---

## 2. Business Problem

Customer churn is a major problem for subscription-based businesses.

When an existing customer cancels their service, the company loses recurring revenue and may need to spend additional money to acquire a replacement customer.

The business wants to answer:

> "Which existing customers are most likely to churn?"

If customers at high risk of churn can be identified early, the company can take preventive actions such as:

- Offering personalized plans
- Providing discounts
- Improving customer support
- Contacting high-risk customers
- Offering contract upgrades
- Investigating service problems

Therefore, the goal is not simply to build a highly accurate model.

The goal is to build a system that can identify customers at risk of leaving and provide useful information for business decisions.

---

## 3. Machine Learning Problem

This is a supervised binary classification problem.

We have historical customer information and a known outcome:

```
Customer Features
       ↓
Machine Learning Model
       ↓
Churn / No Churn
```

The target variable is: **Churn**

Possible values:

- `Yes` → Customer left
- `No` → Customer stayed

The model will also produce a probability.

**Example:**

```
Customer ID: 7590-VHVEG
Churn Probability: 0.82
Prediction: Churn
Risk Level: High
```

---

## 4. Dataset

### Dataset Name

IBM Telco Customer Churn Dataset

The commonly used version contains approximately 7,000 customer records and information about:

- Customer demographics
- Account information
- Services
- Contract type
- Payment method
- Monthly charges
- Total charges
- Churn status

### Why Use This Dataset?

This dataset is useful for this project because it allows us to demonstrate several important ML engineering concepts:

1. Binary classification
2. Missing-value handling
3. Categorical variables
4. Numerical variables
5. Feature engineering
6. Class imbalance
7. Model comparison
8. Precision/Recall/F1 evaluation
9. Business-oriented prediction
10. Model explainability
11. API deployment

It is much more useful for an ML portfolio than a very small toy dataset such as Iris.

---

## 5. Dataset Features

The main columns include:

| Feature | Type | Meaning |
|---|---|---|
| customerID | Categorical | Unique customer identifier |
| gender | Categorical | Customer gender |
| SeniorCitizen | Binary | Whether customer is a senior citizen |
| Partner | Categorical | Whether customer has a partner |
| Dependents | Categorical | Whether customer has dependents |
| tenure | Numerical | Number of months with the company |
| PhoneService | Categorical | Whether phone service is active |
| MultipleLines | Categorical | Multiple phone lines |
| InternetService | Categorical | Internet service type |
| OnlineSecurity | Categorical | Online security subscription |
| OnlineBackup | Categorical | Online backup subscription |
| DeviceProtection | Categorical | Device protection subscription |
| TechSupport | Categorical | Technical support subscription |
| StreamingTV | Categorical | Streaming TV subscription |
| StreamingMovies | Categorical | Streaming movie subscription |
| Contract | Categorical | Contract type |
| PaperlessBilling | Categorical | Whether billing is paperless |
| PaymentMethod | Categorical | Payment method |
| MonthlyCharges | Numerical | Monthly amount charged |
| TotalCharges | Numerical | Total amount charged |
| Churn | Target | Whether customer left |

---

## 6. Why These Features Matter

We should not blindly put every column into the model. We need to understand why each feature could be related to churn.

### tenure

Customers with very short tenure may have a higher probability of leaving.

**Example:** `tenure = 2 months` may indicate a newer customer.

### Contract

Contract type can strongly influence customer retention.

For example:

- Month-to-month
- One year
- Two year

Customers on longer contracts may behave differently from customers on month-to-month contracts.

### MonthlyCharges

Higher monthly charges may influence customer churn.

However, we should not assume that higher charges automatically cause churn. The model must learn the relationship from data.

### TotalCharges

This represents the total amount charged to the customer.

It can contain information related to customer tenure and spending. We must also investigate whether it creates redundancy with other variables.

### TechSupport

Customers without technical support may have a different churn pattern.

This is a useful feature to investigate during EDA.

### PaymentMethod

Different payment methods may be associated with different churn behavior.

Again, correlation does not automatically mean causation.

---

## 7. Target Variable

The target variable is: **Churn**

**Example:**

```
Churn
-----
Yes
No
No
Yes
No
```

We convert it into a machine-learning target such as:

- `No` → 0
- `Yes` → 1

Therefore:

- `0` = Customer stayed
- `1` = Customer churned

---

## 8. Important Data Quality Problems

Before training a model, we will investigate:

- Missing values
- Duplicate records
- Incorrect data types
- Invalid numerical values
- Unexpected categories
- Outliers
- Class imbalance
- Data leakage

One important issue in this dataset is that `TotalCharges` may be interpreted as numeric but can contain blank values.

Therefore, we need to:

```
Convert TotalCharges → Numeric
                  ↓
Handle invalid/blank values
                  ↓
Validate the result
```

We should never silently ignore data-quality problems.

---

## 9. Data Leakage

Data leakage occurs when information unavailable at prediction time is accidentally used by the model.

For example, imagine the company wants to predict churn today.

We cannot use: **Future cancellation date**

because that information would not be available when making the prediction.

Therefore, every feature must be evaluated from a real-world prediction perspective.

---

## 10. Exploratory Data Analysis

The EDA stage should answer business questions.

1. What percentage of customers churn?
2. Does churn differ by contract type?
3. Does churn differ by tenure?
4. Does monthly spending relate to churn?
5. Do customers without technical support churn more?
6. Does payment method show different churn behavior?
7. Are numerical features skewed?
8. Are there extreme values?

The objective of EDA is not to create many graphs. The objective is to discover useful patterns and data problems.

---

## 11. Data Preprocessing

The preprocessing pipeline will include:

```
Raw Data
   ↓
Remove/handle identifier
   ↓
Fix data types
   ↓
Handle missing values
   ↓
Separate features and target
   ↓
Train/Test Split
   ↓
Numerical preprocessing
   ↓
Categorical preprocessing
   ↓
Model
```

---

## 12. Numerical Features

Examples:

- tenure
- MonthlyCharges
- TotalCharges

Depending on the selected model, numerical features may be scaled.

For example, `StandardScaler` will be considered for models such as Logistic Regression.

Tree-based models generally do not require feature scaling.

This gives us an opportunity to explain an important ML concept during the interview.

---

## 13. Categorical Features

Examples:

- Contract
- PaymentMethod
- InternetService
- TechSupport

These cannot directly be given to most traditional ML models as raw strings.

We can use `OneHotEncoder` to transform categories into numerical representations.

---

## 14. Train/Test Split

We will split the dataset into training and testing data.

**Example:**

- Training Data → 80%
- Testing Data → 20%

We should use a stratified split because churn is a classification target and class proportions should be preserved.

The test set must remain unseen during model training and tuning.

---

## 15. Baseline Model

We first build a baseline.

The first model will be: **Logistic Regression**

**Why?** Because it is:

- Simple
- Interpretable
- Fast
- Strong as a classification baseline
- Useful for understanding feature relationships

We should not immediately jump to a complex model.

---

## 16. Candidate Models

We will compare multiple algorithms.

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting / XGBoost

The final model should be selected based on evaluation results, not popularity.

---

## 17. Why Accuracy Is Not Enough

Suppose:

- 95% of customers stay
- 5% of customers churn

A model that predicts `Everyone → No Churn` could achieve approximately 95% accuracy while being useless for finding churners.

Therefore, we will evaluate:

- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion Matrix

---

## 18. Business Metric

For this problem, recall for the churn class is particularly important.

**Why?** A false negative means:

```
Customer was going to churn
          ↓
Model predicted "No Churn"
          ↓
Company did not intervene
```

That customer may be lost.

However, very high recall can reduce precision.

Therefore, we need to balance:

- Recall
- Precision
- F1-score
- Business cost

The final classification threshold may also be adjusted instead of blindly using 0.5.

---

## 19. Model Comparison

**Example format:**

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | TBD | TBD | TBD | TBD |
| Decision Tree | TBD | TBD | TBD | TBD |
| Random Forest | TBD | TBD | TBD | TBD |
| XGBoost | TBD | TBD | TBD | TBD |

**Important:** Results will be filled only after actually training the models.

We will never invent performance numbers.

---

## 20. Cross-Validation

After creating candidate models, we will use cross-validation to obtain a more reliable estimate of model performance.

```
Training Data
     ↓
K-Fold Cross Validation
     ↓
Fold 1
Fold 2
Fold 3
Fold 4
Fold 5
     ↓
Average Performance
```

This helps us understand whether the model performs consistently across different subsets of the training data.

---

## 21. Hyperparameter Tuning

For the strongest candidate model, we will tune relevant hyperparameters.

**Possible approaches:**

- GridSearchCV
- RandomizedSearchCV

Example parameters for a tree-based model could include:

- `n_estimators`
- `max_depth`
- `learning_rate`
- `min_samples_split`

The exact parameters will depend on the final algorithm.

---

## 22. Model Explainability

A prediction alone is not enough.

**Example:**

```
Prediction: High Churn Risk
Probability: 0.84
```

The business also wants: **"Why?"**

We will investigate model explainability using appropriate techniques such as SHAP.

**Example explanation:**

High churn risk because of:

- Short tenure
- Month-to-month contract
- High monthly charges
- No technical support

The explanation must be interpreted as model behavior, not automatically as proof of causation.

---

## 23. Prediction Output

The production system should return something similar to:

```json
{
  "churn_probability": 0.84,
  "prediction": "Churn",
  "risk_level": "High"
}
```

Risk levels can be defined using documented thresholds.

**Example:**

| Probability Range | Risk Level |
|---|---|
| 0.00–0.39 | Low |
| 0.40–0.69 | Medium |
| 0.70–1.00 | High |

These thresholds should be treated as business decisions and validated rather than presented as universal rules.

---

## 24. API

The trained model will be exposed through FastAPI.

**Example endpoint:** `POST /predict`

**Input:**

```json
{
  "tenure": 4,
  "monthly_charges": 85.5,
  "contract": "Month-to-month",
  "internet_service": "Fiber optic",
  "tech_support": "No"
}
```

**Output:**

```json
{
  "prediction": "Churn",
  "probability": 0.84,
  "risk_level": "High"
}
```

---

## 25. API Health Check

A production-style API should also provide: `GET /health`

**Example:**

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

---

## 26. Input Validation

The API should reject invalid inputs.

For example, `tenure = -50` should not be accepted.

Similarly, `contract = "ABC123"` should be rejected if that category does not exist.

This demonstrates that we understand that ML systems need software engineering, not only model training.

---

## 27. Project Architecture

```
                     User
                       │
                       ▼
                 Streamlit UI
                       │
                       ▼
                   FastAPI
                       │
                       ▼
              Input Validation
                       │
                       ▼
            Preprocessing Pipeline
                       │
                       ▼
                 ML Model
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
   Churn Probability          Explanation
          │                         │
          └────────────┬────────────┘
                       ▼
                Final Prediction
```

---

## 28. Project Folder Structure

```
customer-churn-ml-system/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   └── 04_model_experimentation.ipynb
│
├── src/
│   ├── data/
│   │   ├── load_data.py
│   │   └── validate_data.py
│   │
│   ├── preprocessing/
│   │   └── pipeline.py
│   │
│   ├── features/
│   │   └── feature_engineering.py
│   │
│   ├── models/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── evaluate.py
│   │
│   └── utils/
│       └── config.py
│
├── api/
│   ├── main.py
│   └── schemas.py
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_model.py
│   └── test_api.py
│
├── models/
│   └── model.pkl
│
├── evaluation/
│   ├── metrics.json
│   ├── confusion_matrix.png
│   └── model_comparison.csv
│
├── app/
│   └── streamlit_app.py
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
├── .env.example
└── README.md
```

---

## 29. Reproducibility

Another person should be able to clone the repository and reproduce the project.

Requirements should be documented in: `requirements.txt`

The project should also include:

- Python version
- Package versions
- Environment variables
- Setup instructions
- Training instructions
- API instructions

---

## 30. Testing

The project will include tests for:

**Data**
Does the preprocessing pipeline handle expected inputs?

**Model**
Does the model return a valid prediction?

**API**
Does `/predict` return the expected response?

**Validation**
Does the API reject invalid customer information?

---

## 31. Docker

The application will be containerized.

**Target workflow:**

```bash
git clone <repository>
cd customer-churn-ml-system
docker compose up
```

The objective is to make the application reproducible across environments.

---

## 32. Deployment

The application should eventually be deployed so that a recruiter can interact with it.

**Deployment architecture:**

```
GitHub
   ↓
Docker
   ↓
Cloud Platform
   ↓
FastAPI
   ↓
Live Application
```

The exact cloud provider can be selected based on cost, availability and project requirements.

---

## 33. Monitoring

A production-oriented version should record:

- Request count
- Prediction latency
- Errors
- Model version
- Input validation failures

This helps identify problems after deployment.

---

## 34. Model Versioning

Every production model should have an identifiable version.

**Example:**

- model_v1
- model_v2
- model_v3

If a new model performs better, we should know exactly which version is being deployed.

---

## 35. Challenges and Solutions

This section is extremely important for interviews.

### Challenge 1 — Missing TotalCharges values

**Problem:** `TotalCharges` contains blank values.

**Solution:** Convert the column to numeric, identify invalid values, and handle them using a documented strategy.

### Challenge 2 — Class imbalance

**Problem:** The number of customers who stayed may be larger than the number who churned.

**Solution:** Investigate the imbalance and evaluate using appropriate classification metrics rather than accuracy alone.

### Challenge 3 — Categorical variables

**Problem:** Machine learning algorithms generally cannot directly consume raw string categories.

**Solution:** Use an appropriate encoding strategy such as OneHotEncoder.

### Challenge 4 — Model selection

**Problem:** A complex model may perform better on training data but generalize poorly.

**Solution:** Compare models using validation and cross-validation performance.

### Challenge 5 — Explainability

**Problem:** The business needs to understand why customers are predicted to churn.

**Solution:** Use model explainability techniques and present the most influential features.

---

## 36. Limitations

This project has several limitations.

1. The dataset is historical.
2. Predictions do not prove causation.
3. Customer behavior can change over time.
4. External factors may not exist in the dataset.
5. Model performance on a public dataset does not guarantee performance on a real company's data.
6. Business intervention costs are not fully represented.

---

## 37. Future Improvements

Possible improvements include:

- Time-based churn modeling
- Customer lifetime value prediction
- Real-time prediction
- Automated model retraining
- Model drift detection
- Experiment tracking with MLflow
- Feature store integration
- Cloud deployment
- A/B testing of retention strategies
- Cost-sensitive threshold optimization

---

## 38. What I Learned

Through this project, I developed practical experience in:

- Python
- Pandas
- NumPy
- SQL
- Exploratory Data Analysis
- Feature Engineering
- Classification
- Cross-validation
- Hyperparameter tuning
- Model evaluation
- Model explainability
- FastAPI
- Docker
- Git/GitHub
- Testing
- Deployment
- Basic MLOps

---

## 39. Interview Explanation

**Short version**

> "I built an end-to-end customer churn prediction system. The business problem was to identify customers who are likely to leave a subscription service so that the company can take preventive action. I performed data validation and EDA, engineered features, compared multiple classification models, evaluated them using precision, recall, F1 and ROC-AUC, and selected the model based on both model performance and business requirements. I then exposed the model through FastAPI, added input validation and explainability, containerized the application with Docker, and prepared it for deployment."

---

## 40. Questions I Should Be Able to Answer

### Business Questions

1. Why did you choose churn prediction?
2. Who would use this system?
3. What happens after predicting churn?
4. What is the cost of a false negative?

### Data Questions

5. Which dataset did you use?
6. Why did you choose this dataset?
7. What is the target variable?
8. Which features were most useful?
9. What missing values did you find?
10. How did you handle them?

### ML Questions

11. Why is this a classification problem?
12. Why did you use Logistic Regression?
13. Why did you use Random Forest?
14. Why did you use XGBoost?
15. How did you prevent overfitting?
16. Why did you use cross-validation?
17. Why isn't accuracy enough?
18. What is precision?
19. What is recall?
20. What is F1-score?
21. What is ROC-AUC?
22. What is a confusion matrix?
23. How did you select the final model?

### Engineering Questions

24. How does your API work?
25. Why FastAPI?
26. Why Docker?
27. How do you validate API input?
28. How would you deploy this?
29. How would you monitor the model?
30. How would you retrain the model?

### Critical Thinking Questions

31. What would you improve?
32. What failed during development?
33. What assumptions did you make?
34. What are the limitations?
35. Would this model work directly for a real company?
36. What would you do if model performance dropped after deployment?

---

## 41. Golden Rule

Do not claim:

> "This model is 99% accurate."

unless you actually trained and evalu
