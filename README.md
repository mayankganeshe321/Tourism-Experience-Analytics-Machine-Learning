# Tourism Experience Analytics

### Data Analytics | Machine Learning | Python | Streamlit
An end-to-end data analytics and machine learning project designed to analyse tourist behaviour, predict attraction ratings, classify tourist visit modes, and recommend similar tourist attractions.

The project transforms tourism transaction data into actionable insights through data preprocessing, exploratory data analysis, machine learning models, and an interactive Streamlit application.

---

## Project Overview
Tourism Experience Analytics focuses on understanding tourist preferences and improving the overall tourism experience using data-driven techniques.

The application provides three major machine learning functionalities:

1. **Attraction Rating Prediction** – Predicts the expected rating of a tourist attraction based on selected input features.
2. **Visit Mode Prediction** – Predicts the tourist's visit category, such as Solo, Couples, Family, Friends, or Business.
3. **Attraction Recommendation System** – Recommends similar attractions using collaborative filtering and item-item similarity.

## Key Features

- Data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Integration of multiple tourism datasets.
- Regression-based attraction rating prediction.
- Multiclass tourist visit mode classification.
- Item-item collaborative filtering recommendation system.
- Interactive web application built with Streamlit.
- Saved machine learning models for application deployment.

## Machine Learning Modules

### 1. Attraction Rating Prediction
**Problem Type:** Regression

A HistGradientBoostingRegressor pipeline predicts the expected attraction rating on a 1–5 scale.

**Evaluation Results:**

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 0.7084 |
| R² Score | 0.1161 |

The model generates rating predictions, although its current R² score indicates limited explanatory and predictive performance.

### 2. Visit Mode Prediction
**Problem Type:** Multiclass Classification

A HistGradientBoostingClassifier predicts the tourist's visit mode.

**Prediction Categories:**

- Business
- Couples
- Family
- Friends
- Solo

**Evaluation Results:**

| Metric | Result |
|---|---:|
| Accuracy | 47.06% |
| Balanced Accuracy | 26.92% |

The model currently faces class imbalance and weak minority-class performance. Further feature engineering, class balancing, and model optimization are required.

### 3. Attraction Recommendation System
**Problem Type:** Collaborative Filtering

An item-item recommendation approach uses cosine similarity to identify attractions with similar user-rating patterns.

The recommendation system uses:

- User-attraction rating patterns.
- Attraction similarity scores.
- A precomputed similarity matrix.
- Attraction information for displaying recommendations.

**Important:** Similarity indicates patterns in user-rating behaviour; it does not guarantee geographical or semantic similarity.

---

## Dataset Information
The project uses nine interconnected datasets:

| Dataset | Description |
|---|---|
| Transaction | Tourist visits and attraction ratings |
| User | Tourist demographic and location identifiers |
| Item | Attraction information |
| Mode | Tourist visit categories |
| Type | Attraction categories |
| City | City information |
| Region | Regional information |
| Country | Country information |
| Continent | Continent information |

**Dataset Statistics:**

- 52,930 tourism transactions.
- 33,530 unique users.
- 30 unique attractions.
- 5 observed tourist visit categories.

The datasets are integrated to create a consolidated master dataset for analysis and model development.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Recommendation System | Cosine Similarity |
| Web Application | Streamlit |
| Model Serialization | Joblib / Pickle |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## Project Structure

```text
Tourism-Experience-Analytics/
│
├── app.py
│
├── data/
│   └── processed/
│       ├── master_dataset.csv
│       └── attraction_info.csv
│
├── models/
│   ├── rating_regression_model.pkl
│   ├── visit_mode_classification_model.pkl
│   └── attraction_recommendation_model.pkl
│
├── notebooks/
│   └── 01_Data_Understanding.ipynb
│
├── requirements.txt
│
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```text
git clone https://github.com/mayankganeshe321/Tourism-Experience-Analytics-Machine-Learning.git
```

### 2. Navigate to the Project Directory

```text
cd Tourism-Experience-Analytics-Machine-Learning
```

### 3. Create a Virtual Environment

```text
python -m venv .venv
```

### 4. Activate the Environment
**Windows PowerShell:**

```text
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```text
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```text
python -m streamlit run app.py
```

The application will be accessible through the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## Application Modules

| Module | Functionality |
|---|---|
| Rating Prediction | Predicts expected attraction ratings |
| Visit Mode Prediction | Classifies tourist visit categories |
| Attraction Recommendation | Suggests similar attractions |

## Future Improvements

- Improve regression performance through advanced feature engineering and hyperparameter optimization.
- Address class imbalance in visit mode classification.
- Evaluate classification performance using class-wise metrics.
- Improve recommendation quality using ranking-based evaluation.
- Incorporate additional contextual and geographical features after validating data consistency.
- Deploy the application on Streamlit Community Cloud.

## Project Objective
The primary objective is to demonstrate how data analytics and machine learning can be applied to tourism data to understand visitor behaviour, predict tourist preferences, and develop an intelligent attraction recommendation system.

---

**Project Category:** Data Analytics & Machine Learning  
**Application Framework:** Streamlit  
**Language:** Python  
**Status:** Developed – Further Model Optimization Recommended