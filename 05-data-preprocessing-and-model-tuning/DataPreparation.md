# Machine Learning Fundamentals – Data Preparation

## 1. Why Data Preparation?

Before training a Machine Learning model, raw data needs to be cleaned and converted into a format that the model can understand.

Typical preparation steps:

1. Handle missing values.
2. Remove unintended duplicates.
3. Identify outliers.
4. Encode categorical data.
5. Understand sparse and dense matrices.
6. Apply feature scaling when required.
7. Split data into training, validation and test datasets.
8. Build preprocessing pipelines.

---

## 2. Missing Values – Imputation

**Imputation means replacing missing values with reasonable values.**

Example:

| Ticket | Waiting time |
|---|---:|
| 101 | 20 |
| 102 | 30 |
| 103 | NaN |
| 104 | 40 |

Common imputation techniques:

| Technique | Meaning | Suitable for |
|---|---|---|
| Mean | Replace with average | Numerical data without strong outliers |
| Median | Replace with middle value | Numerical data with outliers/skew |
| Mode | Replace with most frequent value | Categorical data |
| Constant | Replace with fixed value | When a meaningful default exists |

Python:

```python
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)
```

**Important:**
- `fit()` learns the imputation value.
- `transform()` replaces missing values using the learned value.
- Fit on training data only to prevent data leakage.

---

## 3. Duplicate Records

Duplicates are repeated records in a dataset.

They can give repeated observations more importance and distort model training.

```python
df.duplicated().sum()

df = df.drop_duplicates()
```

Important: Check business rules before removing records. Two records with the same ID are not necessarily identical or invalid.

---

## 4. Outliers

Outliers are unusually high or low values compared with the rest of the dataset.

Example:

Ticket waiting times:

`10, 15, 20, 25, 30, 5000`

Here, 5000 is an unusual value.

Common detection techniques:

- IQR (Interquartile Range)
- Z-score
- Box plot

Do not automatically remove outliers. First determine whether they represent genuine exceptional cases or data errors.

---

# 5. Categorical Encoding

Encoding converts text categories into numerical representations that ML algorithms can process.

### A. One-Hot Encoding

**When:** Categories have no natural order.

Real-life example: Payment method.

| Payment | Cash | UPI | Card |
|---|---:|---:|---:|
| Cash | 1 | 0 | 0 |
| UPI | 0 | 1 | 0 |
| Card | 0 | 0 | 1 |

Python:

```python
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(handle_unknown="ignore")

X_encoded = encoder.fit_transform(df[["payment"]])
```

Other examples:
- Department
- City
- Browser
- Payment method

Remember: One category becomes one separate binary column.

### B. Ordinal Encoding

**When:** Categories have a meaningful order or ranking.

Real-life example: Priority.

| Priority | Encoded |
|---|---:|
| Low | 0 |
| Medium | 1 |
| High | 2 |

Python:

```python
from sklearn.preprocessing import OrdinalEncoder

encoder = OrdinalEncoder(
    categories=[["Low", "Medium", "High"]]
)

X_encoded = encoder.fit_transform(df[["priority"]])
```

Other examples:
- Satisfaction: Poor, Average, Good, Excellent.
- Size: Small, Medium, Large.
- Education: School, Graduate, Postgraduate.

Remember: Numbers represent a meaningful order.

### C. Label Encoding

**When:** Commonly used to convert classification target labels (`y`) into numerical values.

Real-life example: Ticket status.

| Status | Encoded |
|---|---:|
| Open | 0 |
| Closed | 1 |
| Pending | 2 |

Python:

```python
from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

y = encoder.fit_transform(df["status"])
```

Other examples:
- Spam / Not Spam.
- Approved / Rejected.
- Cat / Dog.

Important: Label Encoding assigns numerical IDs; the numbers do not necessarily represent meaningful order. Avoid arbitrary label encoding for nominal input features.

### D. Target Encoding

**When:** A categorical feature has many unique values and useful predictive information.

Real-life example: Predicting delivery time based on location.

| Location | Average delivery time |
|---|---:|
| Area A | 20 |
| Area B | 35 |
| Area C | 25 |

Each location is represented by a statistic calculated from the target variable.

Python:

```python
from sklearn.preprocessing import TargetEncoder

encoder = TargetEncoder()

X_encoded = encoder.fit_transform(
    df[["location"]],
    df["delivery_time"]
)
```

Remember:
- Useful for high-cardinality features.
- Can reduce the number of generated columns.
- Requires careful cross-fitting to prevent target leakage.

### Encoding – Quick Comparison

| Technique | Real-life example | When to use |
|---|---|---|
| One-Hot | Payment method | Unordered categories |
| Ordinal | Priority | Ordered categories |
| Label | Ticket status (target) | Classification labels |
| Target | Delivery location | High-cardinality predictive features |

For now, master One-Hot, Ordinal and Label Encoding. Understand Target Encoding conceptually.

---

# 6. Cardinality

**Cardinality means the number of unique values in a categorical column.**

Example:

| Column | Unique values | Cardinality |
|---|---:|---|
| Priority | 3 | Low |
| Department | 5 | Low |
| Country | 100 | High |
| User ID | 50,000 | Very high |

### Why does cardinality matter?

One-Hot Encoding creates one column for each category.

For example:
- Priority with 3 values → 3 columns.
- Country with 100 values → approximately 100 columns.
- User ID with 50,000 values → potentially 50,000 columns.

This can lead to:
- Increased memory consumption.
- High-dimensional datasets.
- Slower training.
- Sparse matrices with many zeros.
- Overfitting when categories have very few observations.

### How to check cardinality?

```python
df["priority"].nunique()
df["department"].nunique()
```

### Encoding selection based on cardinality

| Data | Suitable approach |
|---|---|
| Low cardinality, unordered | One-Hot |
| Ordered categories | Ordinal |
| High cardinality, predictive | Consider Target Encoding |
| Identifier such as transaction ID | Usually exclude |

Important: Cardinality is a guideline, not a fixed rule. High cardinality does not automatically mean Target Encoding.

---

# 7. Sparse Matrix vs Dense Matrix

These describe how numerical data is stored.

### Dense Matrix

Stores every value, including zeros.

Example:

```python
[
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
]
```

All 9 values are stored.

### Sparse Matrix

Efficiently stores mostly non-zero values and their positions, avoiding explicit storage of unnecessary zeros.

Conceptually:

```text
Values:    [1, 1, 1]
Positions: [(0,0), (1,1), (2,2)]
```

Python:

```python
from scipy.sparse import csr_matrix

sparse = csr_matrix([
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
])
```

### Why do we need sparse matrices?

Imagine:
- 10,000 rows.
- 5,000 unique product categories.
- One-Hot Encoding creates 5,000 columns.

Most values will be zero.

Storing all these zeros wastes memory. Sparse matrices provide more efficient storage.

**Remember:**
- Dense = Stores all values.
- Sparse = Efficiently stores mostly non-zero values.
- Sparse does not mean missing values.
- One-Hot Encoding often produces sparse matrices.

---

# 8. Feature Scaling

Scaling brings numerical features into comparable ranges.

Example:

| Feature | Value |
|---|---:|
| Age | 35 |
| Salary | 300000 |
| Experience | 12 |

Different features have different numerical ranges.

### A. StandardScaler

Transforms data using mean and standard deviation.

Formula:

```text
z = (x - mean) / standard_deviation
```

Python:

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### B. MinMaxScaler

Usually transforms values into the range 0 to 1.

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
```

### Do all ML models need scaling?

| Algorithm | Scaling needed? |
|---|---|
| Decision Tree | Generally No |
| Random Forest | Generally No |
| Logistic Regression | Usually Yes |
| KNN | Usually Yes |
| K-Means | Usually Yes |
| Neural Networks | Usually Yes |

Remember: Fit the scaler on training data only.

---

# 9. Features (X) and Target (y)

Machine Learning models learn relationships between input features and the target.

- X = Input features.
- y = Target value to predict.

Example: Ticket waiting-time prediction.

```python
X = df[["queue_size", "priority"]]

y = df["wait_minutes"]
```

Here:
- `queue_size` and `priority` are inputs.
- `wait_minutes` is the prediction target.

---

# 10. Train, Validation and Test Split

We divide the dataset to train and evaluate the model fairly.

| Dataset | Purpose |
|---|---|
| Training | Train the model |
| Validation | Compare models and tune hyperparameters |
| Test | Final unbiased evaluation |

Example:

```python
from sklearn.model_selection import train_test_split

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)
```

This gives approximately:
- 80% training.
- 10% validation.
- 10% testing.

Remember: Never use test data to tune your model.

For time-dependent data, use chronological splitting instead of random splitting when appropriate.

---

# 11. Data Leakage

Data leakage happens when information that should not be available during training improperly influences the model.

Examples:

1. Calculating median imputation values using the entire dataset before splitting.
2. Scaling the entire dataset before splitting.
3. Using future information that would not be available at prediction time.
4. Including the target itself or information derived from the target in input features.

Why is it dangerous?

The model may appear to perform very well during evaluation but perform poorly on genuinely unseen data.

Solution:
- Split data first.
- Fit preprocessing on training data.
- Use Pipeline and ColumnTransformer.

---

# 12. Feature Engineering

Feature engineering means creating or transforming features to help the model identify useful patterns.

Example:

Instead of using only queue size, we could create:

- Number of high-priority tickets.
- Time of day.
- Day of week.
- Average historical waiting time.

Good features can improve model performance.

---

# 13. Scikit-learn Pipeline

A Pipeline combines preprocessing and model training into one reusable workflow.

Example:

```python
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeRegressor

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", DecisionTreeRegressor())
])

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)
```

### Why use Pipeline?

- Connects preprocessing and model training.
- Reuses the same transformations during prediction.
- Reduces data leakage risks.
- Makes hyperparameter tuning easier.
- Keeps code organized.

Remember:

`fit()` learns preprocessing values and trains the model.

`predict()` applies the learned transformations before making predictions.

---

# 14. ColumnTransformer

In real-world datasets, numerical and categorical columns need different preprocessing.

Example:

| queue_size | priority | department |
|---:|---|---|
| 5 | High | IT |
| 2 | Low | HR |
| NaN | Medium | Finance |

Different transformations are needed:

| Column type | Transformation |
|---|---|
| Numerical | Median imputation |
| Categorical | Mode imputation + One-Hot Encoding |

Python:

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

numeric_features = ["queue_size"]

categorical_features = ["priority", "department"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])
```

### Pipeline vs ColumnTransformer

| Pipeline | ColumnTransformer |
|---|---|
| Connects sequential processing steps | Applies different processing to different columns |
| Example: Imputer → Model | Example: Numerical → Imputer; Categorical → Encoder |
| Organizes the full workflow | Organizes column-specific preprocessing |

### Combining Both

```python
from sklearn.tree import DecisionTreeRegressor

model = Pipeline([
    ("preprocessor", preprocessor),
    ("decision_tree", DecisionTreeRegressor(max_depth=4))
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)
```

The complete workflow is:

Raw data → ColumnTransformer → Processed features → Decision Tree → Predictions.

Important: Do not include the prediction target in the input features. For example, if `wait_minutes` is the target, it must not also appear in `X`.

---

# 15. Final Revision – Important Concepts

| Concept | Meaning |
|---|---|
| Imputation | Replace missing values |
| Duplicates | Repeated records |
| Outliers | Unusually high or low values |
| One-Hot Encoding | Separate binary columns for categories |
| Ordinal Encoding | Convert ordered categories into numbers |
| Label Encoding | Convert target labels into numbers |
| Target Encoding | Represent categories using target statistics |
| Cardinality | Number of unique categories |
| Sparse Matrix | Efficient storage of mostly-zero data |
| Dense Matrix | Stores all values |
| StandardScaler | Standardizes numerical features |
| MinMaxScaler | Scales features into a fixed range |
| X | Input features |
| y | Target |
| Train Data | Used to train |
| Validation Data | Used to tune and compare |
| Test Data | Used for final evaluation |
| Data Leakage | Improper information influencing training |
| Feature Engineering | Create useful input features |
| Pipeline | Connect processing and model steps |
| ColumnTransformer | Apply different processing to different columns |

---

# 16. Learning Roadmap – What Comes Next?

After this foundation, follow this sequence:

1. Decision Trees
2. Gini Impurity
3. Entropy and Information Gain
4. Overfitting and Underfitting
5. Model Evaluation
6. Hyperparameter Tuning
7. Random Forest
8. Gradient Boosting
9. Clustering (K-Means)

**Learning objective:** Understand how raw data is cleaned, transformed and prepared before it is used to train a Machine Learning model.
