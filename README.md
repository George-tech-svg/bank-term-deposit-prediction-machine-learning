# Bank Term Deposit Prediction - Machine Learning

## End-to-End Machine Learning Project for Bank Marketing Campaign Optimization

---

## Project Overview

This project predicts whether a bank customer will subscribe to a term deposit. The model helps banks optimize their marketing campaigns by identifying customers most likely to subscribe.

**Business Problem:** A Portuguese banking institution wants to improve its direct marketing campaign efficiency by targeting customers who are most likely to subscribe to a term deposit.

**Solution:** A machine learning model that analyzes customer data and predicts subscription probability.

**Evaluation:** The leakage-safe, pre-call model achieves **49.6% precision and 48.4% recall** on an untouched test split. Call duration is excluded because it is not known before contacting a customer.

---

# Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Project Structure](#project-structure)
4. [Visualizations](#visualizations)
5. [Key Findings from Analysis](#key-findings-from-analysis)
6. [Models Tested](#models-tested)
7. [Final Model Performance](#final-model-performance)
8. [How to Run This Project](#how-to-run-this-project)
9. [How to Use the Flask API](#how-to-use-the-flask-api)
10. [API Endpoints Summary](#api-endpoints-summary)
11. [Files Explained](#files-explained)
12. [Technologies Used](#technologies-used)
13. [Results Summary](#results-summary)
14. [Future Improvements](#future-improvements)
15. [Author & Certifications](#author--certifications)

---

# Dataset

The dataset contains **45,211 customer records** with **17 features**.

---

## Column Descriptions

| Column | Type | Description |
|--------|------|-------------|
| age | Numeric | Customer age |
| job | Categorical | Job type (management, blue-collar, student, etc.) |
| marital | Categorical | Marital status (married, single, divorced) |
| education | Categorical | Education level (primary, secondary, tertiary) |
| default | Categorical | Has credit default? (yes, no) |
| balance | Numeric | Average yearly balance in euros |
| housing | Categorical | Has housing loan? (yes, no) |
| loan | Categorical | Has personal loan? (yes, no) |
| contact | Categorical | Contact communication type (cellular, telephone) |
| day | Numeric | Last contact day of month |
| month | Categorical | Last contact month of year |
| duration | Numeric | Last contact duration in seconds |
| campaign | Numeric | Number of contacts during this campaign |
| pdays | Numeric | Days since last contact from previous campaign |
| previous | Numeric | Number of contacts before this campaign |
| poutcome | Categorical | Outcome of previous campaign (success, failure, unknown) |
| y | Target | Customer subscribed? (yes, no) |

---

# Project Structure

```text
bank-term-deposit-prediction-machine-learning/
│
├── data/
│   └── bank-full.csv                     # Raw data file
│
├── scripts/
│   ├── 01_load_data.ipynb               # Load and inspect data
│   ├── 02_clean_data.ipynb              # Clean and prepare data
│   ├── 03_analyze_data.ipynb            # Exploratory data analysis
│   ├── 04_visualize_data.ipynb          # Create visualizations
│   ├── 05_build_features.ipynb          # Feature engineering
│   ├── 06_train_model.ipynb             # Train and compare models
│   └── 07_evaluate_model.ipynb          # Evaluate final model
│
├── deployment/
│   ├── best_model.pkl                   # Trained model
│   ├── preprocessor.pkl                 # Data preprocessor
│   ├── requirements.txt                 # API dependencies
│   └── app.py                           # Flask API
│
├── outputs/
│   ├── cleaned_data/                    # Processed datasets
│   ├── figure/                          # Generated visualizations
│   ├── models/                          # Backup models
│   └── reports/                         # Analysis reports
│
├── src/
│   ├── config.py                        # Configuration settings
│   ├── modeling.py                      # Shared feature and model helpers
│   ├── train_model.py                   # Train, compare, and evaluate models
│   └── visualizations.py                # Regenerate presentation-ready charts
│
├── requirements.txt                     # Main dependencies
└── README.md                            # Project documentation
```

---

# Visualizations

Regenerate all presentation-ready figures from the raw dataset with:

```bash
python -m src.visualizations
```

The correlation heatmap uses only pre-call numeric features. Call duration appears in descriptive plots only; it is unavailable before contacting a customer and is excluded from the prediction model. Distribution and box plots disclose their percentile clipping/outlier handling.

## Target Variable Distribution

![Target Distribution](outputs/figure/target_distribution.png)

**Insight:** The dataset is imbalanced - only 11.7% of customers subscribed.

---

## Categorical Features vs Subscription Rate

![Categorical Features](outputs/figure/categorical_features_target.png)

### Key Insights

- March campaigns: 52% subscription rate
- Previous success: 64.7% subscription rate
- Students: 28.7% subscription rate
- May campaigns: Only 6.7% subscription rate

---

## Numerical Features Distribution

![Numerical Distributions](outputs/figure/numerical_distributions.png)

### Key Insights

- Age distribution is roughly normal
- Balance is heavily right-skewed
- Most customers receive 1-2 campaign calls

---

## Box Plots: Subscribers vs Non-Subscribers

![Box Plots Comparison](outputs/figure/boxplots_comparison.png)

### Key Insights

- Boxplot outliers are hidden and whiskers show the 5th–95th percentiles for readability
- Duration is shown descriptively only; it is not used for pre-call predictions
- Campaign contact counts are skewed, so distribution figures disclose their percentile cap

---

## Correlation Heatmap

![Correlation Heatmap](outputs/figure/correlation_heatmap.png)

### Key Insight

The heatmap excludes duration to reflect the features available before a call. Correlations describe associations, not causal effects.

---

## Model Comparison Chart

![Model Comparison](outputs/figure/model_comparison.png)

### Key Insight

The chart compares the four leakage-safe classifiers on the validation split. HistGradientBoosting achieved the highest average precision.

---

# Key Findings from Analysis

| Finding | Insight | Business Action |
|---------|---------|-----------------|
| Best month | March (52%) | Run major campaigns in March |
| Worst month | May (6.7%) | Avoid marketing in May |
| Best job type | Student (28.7%) | Target students |
| Best education | Tertiary (15.0%) | Target university educated |
| Housing loan | No loan = 16.7% | Focus on customers without housing loans |
| Previous outcome | Success = 64.7% | Re-target previous subscribers |

---

# Models Tested

The classifiers were compared on the same stratified validation split using average precision (the primary metric for an imbalanced target). The decision threshold for each was selected to maximize validation F1.

| Model | Validation Average Precision | Validation F1 |
|-------|-------------------------------|---------------|
| Logistic Regression (balanced) | 0.4148 | 0.4592 |
| Random Forest (balanced) | 0.4497 | 0.4818 |
| Extra Trees (balanced) | 0.4455 | 0.4773 |
| HistGradientBoosting (balanced) | **0.4665** | **0.4948** |

---

# Final Model Performance

## Selected Model: HistGradientBoosting (balanced)

The winning model was selected by validation average precision, with validation F1 as a tie-breaker. Its decision threshold (0.6942) was selected on validation data. The test split was held out from model and threshold selection.

| Metric | Value | Simple Meaning |
|--------|-------|----------------|
| Average precision | 45.9% | Precision/recall ranking quality across thresholds |
| Recall | 48.4% | Finds about 48 of every 100 subscribers |
| Precision | 49.6% | About 50 of every 100 recommended calls subscribe |
| F1 | 49.0% | Combined precision/recall score |
| Accuracy | 88.2% | Overall correct predictions |
| Balanced accuracy | 70.9% | Average accuracy across both target classes |

The test set's positive-class rate is 11.7%, which is the average-precision baseline for a non-informative ranker. Accuracy alone is misleading here: predicting every customer as a non-subscriber would achieve about 88.3% accuracy.

---

## Confusion Matrix Results

- True Negatives: 7,465
- False Positives: 520
- False Negatives: 546
- True Positives: 512

---

# How to Run This Project

## Prerequisites

- Python 3.11 or higher
- pip package manager

---

## Step 1: Navigate to Project Folder

```bash
cd bank-term-deposit-prediction-machine-learning
```

---

## Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 3: Train, compare, evaluate, and save the selected model

From the project root, run:

```bash
python -m src.train_model
```

This evaluates four classifiers using a stratified train/validation/test split, selects by validation average precision, chooses the threshold using validation F1, and writes the model and metrics to both `outputs/models/` and `deployment/`. The held-out test split is not used for model selection.

The first four notebooks remain available for data exploration; Notebook 04 retains its older chart code. Notebooks 05-07 contain the earlier feature/model workflow and can overwrite or evaluate stale artifacts. Use `python -m src.visualizations` for the current charts and the training command above for deployable model artifacts.

Run the focused tests after installing both dependency sets:

```bash
python -m pip install -r deployment/requirements.txt
python -m unittest discover -s tests
```

## Optional: Run the exploratory notebooks in order

Open Jupyter Notebook or VS Code and run sequentially:

```text
scripts/01_load_data.ipynb
scripts/02_clean_data.ipynb
scripts/03_analyze_data.ipynb
scripts/04_visualize_data.ipynb
scripts/05_build_features.ipynb
scripts/06_train_model.ipynb
scripts/07_evaluate_model.ipynb
```

---

# How to Use the Flask API

## Step 1: Navigate to Deployment Folder

```bash
cd deployment
```

---

## Step 2: Install API Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 3: Run the API

```bash
python app.py
```

---

## Expected Output

```text
Running on http://127.0.0.1:5000

Running on http://192.168.x.x:5000
```

---

# API Testing Examples

## Test 1: Health Check

Open your browser and go to:

```text
http://localhost:5000/health
```

### Expected Response

```json
{"model_loaded":true,"status":"healthy"}
```

---

## Test 2: Single Prediction Using Python

```python
import requests

url = "http://localhost:5000/predict"

customer = {
    "age": 35,
    "job": "management",
    "marital": "married",
    "education": "tertiary",
    "default": "no",
    "balance": 2000,
    "housing": "no",
    "loan": "no",
    "contact": "cellular",
    "day": 15,
    "month": "mar",
    "campaign": 2,
    "pdays": -1,
    "previous": 0,
    "poutcome": "unknown"
}

response = requests.post(url, json=customer)
print(response.json())
```

---

## Expected Response

The JSON response includes `prediction`, `probability`, `probability_percent`, and `recommendation`. The exact values depend on the trained model artifacts.

`duration` is intentionally not required or used. The returned score comes from a class-weighted model and should not be treated as a calibrated customer-level probability. The call recommendation uses the validation-selected threshold saved with the model.

---

## Test 3: Batch Prediction

```python
import requests

url = "http://localhost:5000/predict_batch"

batch_data = {
    "customers": [
        {
            "customer_id": 1,
            "age": 35,
            "job": "management",
            "marital": "married",
            "education": "tertiary",
            "default": "no",
            "balance": 2000,
            "housing": "no",
            "loan": "no",
            "contact": "cellular",
            "day": 15,
            "month": "mar",
            "campaign": 2,
            "pdays": -1,
            "previous": 0,
            "poutcome": "unknown"
        },
        {
            "customer_id": 2,
            "age": 45,
            "job": "blue-collar",
            "marital": "married",
            "education": "secondary",
            "default": "no",
            "balance": 500,
            "housing": "yes",
            "loan": "no",
            "contact": "cellular",
            "day": 20,
            "month": "may",
            "campaign": 3,
            "pdays": -1,
            "previous": 0,
            "poutcome": "unknown"
        }
    ]
}

response = requests.post(url, json=batch_data)
print(response.json())
```

---

## Test 4: Using PowerShell (Windows)

```powershell
$body = '{"age":35,"job":"management","marital":"married","education":"tertiary","default":"no","balance":2000,"housing":"no","loan":"no","contact":"cellular","day":15,"month":"mar","campaign":2,"pdays":-1,"previous":0,"poutcome":"unknown"}'

Invoke-RestMethod -Uri "http://localhost:5000/predict" -Method POST -Body $body -ContentType "application/json"
```

---

# API Endpoints Summary

| Endpoint | Method | What it does |
|----------|--------|---------------|
| / | GET | Returns API information |
| /health | GET | Returns model status |
| /predict | POST | Predict for one customer |
| /predict_batch | POST | Predict for multiple customers |

---

# Files Explained

| File/Folder | Purpose |
|-------------|---------|
| data/bank-full.csv | Raw dataset |
| scripts/01_load_data.ipynb | Load and inspect data |
| scripts/02_clean_data.ipynb | Handle missing values, fix data types |
| scripts/03_analyze_data.ipynb | Statistical analysis |
| scripts/04_visualize_data.ipynb | Create all charts |
| scripts/05_build_features.ipynb | Feature engineering, preprocessing |
| scripts/06_train_model.ipynb | Train and compare 4 models |
| scripts/07_evaluate_model.ipynb | Test final model performance |
| deployment/best_model.pkl | Saved trained model |
| deployment/preprocessor.pkl | Saved data preprocessor |
| deployment/app.py | Flask API code |
| deployment/requirements.txt | API dependencies |
| outputs/figures/ | All visualization images |
| outputs/reports/ | Analysis and performance reports |
| src/config.py | Configuration settings |

---

# Technologies Used

| Category | Technologies |
|----------|--------------|
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Imbalance Handling | SMOTE (imbalanced-learn) |
| API Development | Flask, Gunicorn |
| Model Serialization | Joblib |
| Environment | Python 3.11 |

---

# Results Summary

## Best Month by Subscription Rate

| Month | Subscription Rate |
|-------|-------------------|
| March | 52.0% |
| September | 27.4% |
| October | 20.3% |
| May | 6.7% |

---

## Best Customer Segments by Subscription Rate

| Segment | Subscription Rate |
|---------|-------------------|
| Previous success | 64.7% |
| Student job | 28.7% |
| No housing loan | 16.7% |
| Single marital status | 15.0% |
| Tertiary education | 15.0% |

---

# Business Recommendations

## Priority 1: Campaign Timing Optimization

| Action | Expected Impact |
|--------|-----------------|
| Run major campaigns in March | Higher subscription rates |
| Reduce campaigns in May | Lower wasted marketing budget |
| Contact customers earlier in week | Better response rates |

---

## Priority 2: Customer Targeting

| Target Group | Reason |
|--------------|--------|
| Students | Highest subscription rate |
| Tertiary educated customers | Higher conversion |
| Previous successful subscribers | Highest probability to subscribe |

---

## Priority 3: Model Deployment

| Improvement | Benefit |
|-------------|---------|
| Real-time prediction API | Faster marketing decisions |
| Automated customer scoring | Efficient targeting |
| Dashboard integration | Better monitoring |

---

# Future Improvements

| Area | Potential Enhancement |
|------|----------------------|
| Data | Collect more recent campaign data |
| Features | Add economic indicators (interest rates, CPI) |
| Models | Test neural networks, ensemble methods |
| Deployment | Deploy to cloud (Render, AWS, GCP) |
| Monitoring | Add model performance monitoring |

---

# License

This project is for educational and portfolio purposes.

---

# Author & Certifications

## Author

**George Onyango Ochieng**

- ICT Graduate
- Data Scientist & Machine Learning Enthusiast
- Passionate about solving business problems using data

---

## Professional Certifications

- Data Science  
  https://savanna.alxafrica.com/certificates/flJSZ2Xs6r

- Machine Learning  
  https://savanna.alxafrica.com/certificates/7zsMrEN5m2

- Data Analytics  
  https://savanna.alxafrica.com/certificates/T95s3SPMxZ

- Python Programming  
  https://savanna.alxafrica.com/certificates/Ee8x6JfGCh

- Professional Foundations  
  https://savanna.alxafrica.com/certificates/RYz9rB28SJ

---

# Contact

- Email: georgebabji1220@gmail.com
- Phone: +254 115 136 359
- WhatsApp: https://wa.me/254111866769
- GitHub: https://github.com/George-techsvg
- LinkedIn: https://www.linkedin.com/in/george-onyango-5a5906360/

---

# Final Note

> "Built because I can't help it."

This project demonstrates:

- End-to-end machine learning workflow
- Business problem solving with AI
- Model evaluation and comparison
- API deployment using Flask
- Real-world marketing optimization
- Production-ready machine learning practices

Thank you for reviewing this project.

---

# Quick Commands Reference

```bash
# Clone repository
git clone https://github.com/George-techsvg/bank-term-deposit-prediction-machine-learning.git

# Navigate into project
cd bank-term-deposit-prediction-machine-learning

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter Notebook
jupyter notebook

# Run Flask API
cd deployment
python app.py
```
