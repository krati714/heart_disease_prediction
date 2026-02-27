# ❤️ Heart Disease Prediction using Machine Learning

## 📌 Project Overview

This project aims to predict the likelihood of heart disease using patient medical records.  
The dataset contains demographic and clinical features, and machine learning models are applied to classify whether a person has heart disease or not.

The project includes:

- Data Cleaning
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Model Training
- Model Evaluation
- Model Comparison

---

## 📊 Dataset Information

Dataset: UCI Heart Disease Dataset  
Source: Kaggle  
Link: https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data 

Total Records: 920  
Total Features: 15 Input Features + 1 Target Variable  

Target:
- 0 → No Heart Disease  
- 1 → Heart Disease  

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

## 🔎 Step-by-Step Project Workflow

### 1️⃣ Importing Libraries

Imported required libraries for data analysis, visualization, and modeling:
- pandas
- numpy
- matplotlib
- seaborn
- sklearn

---

### 2️⃣ Data Loading

```python
df = pd.read_csv("heart.csv")
```

Initial inspection was done using:
- `df.head()`
- `df.shape()`
- `df.info()`
- `df.columns`

---

### 3️⃣ Data Cleaning

Checked missing values using:

```python
df.isnull().sum()
```

Handled missing numerical values using mean imputation:

```python
df.fillna(df.mean(numeric_only=True), inplace=True)
```

Cleaned column names:

```python
df.columns = df.columns.str.strip()
```

---

### 4️⃣ Target Variable Processing

The original dataset had multi-class target values (0–4).

To simplify the prediction problem and make it practical for healthcare use cases, the target was converted into binary classification:

```python
df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)
```

Now:
- 0 → No Disease
- 1 → Disease

---

### 5️⃣ Exploratory Data Analysis (EDA)

Performed:

- Target Distribution Plot
- Statistical Summary using `df.describe()`
- Correlation Heatmap
- Age vs Target Boxplot

Key Observations:

- Age shows noticeable relationship with heart disease.
- Cholesterol and resting blood pressure contribute to prediction.
- Some features show moderate correlation with the target variable.

---

### 6️⃣ Feature & Target Split

```python
X = df.drop('target', axis=1)
y = df['target']
```

---

### 7️⃣ Train-Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

---

### 8️⃣ Data Type Conversion

Ensured compatibility with machine learning models:

```python
X_train = X_train.astype(float)
X_test = X_test.astype(float)
```

---

## 🤖 Model Training

### 1️⃣ Logistic Regression

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
```

Accuracy: **84.8%**

Evaluation included:
- Accuracy Score
- Classification Report
- Confusion Matrix

---

### 2️⃣ Random Forest Classifier

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier()
rf.fit(X_train, y_train)
```

Accuracy: **87.5%**

Random Forest outperformed Logistic Regression.

---

## 📈 Model Comparison

| Model                  | Accuracy |
|------------------------|----------|
| Logistic Regression    | 84.8%    |
| Random Forest          | 87.5%    |

Best Performing Model: **Random Forest**

---

## 💡 Key Insights

- Age is a significant predictor of heart disease.
- Cholesterol and blood pressure influence risk level.
- Random Forest handles feature interactions more effectively.
- The model can assist in early detection of high-risk patients.

---

## 🎯 Conclusion

This project demonstrates how machine learning techniques can be applied to healthcare data to predict heart disease risk.

With further hyperparameter tuning, cross-validation, and deployment, the model can be developed into a real-world decision support system.

---

## 🚀 Future Improvements

- Hyperparameter tuning
- ROC-AUC evaluation
- Feature importance visualization
- Cross-validation
- Deployment using Flask or Streamlit

---

## 👩‍💻 Author

Krati Chaurasia  
Data Analytics 
