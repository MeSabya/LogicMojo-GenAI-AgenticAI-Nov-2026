# Hyperparameter Tuning – GridSearchCV vs RandomizedSearchCV

## 1. What is Hyperparameter Tuning?

Hyperparameters are settings that we define before training a model.

For a Decision Tree, common hyperparameters are:

- `max_depth`: Maximum depth of the tree.
- `min_samples_split`: Minimum number of samples required to split a node.
- `min_samples_leaf`: Minimum number of samples required in a leaf node.

Hyperparameter tuning means trying different combinations of these settings to find a model that performs well on unseen data.
overfitting: a Decision Tree can become too complex and memorize training data instead of learning general patterns.

Hyperparameter tuning helps us control that complexity and find settings that give better performance on unseen data.

## 2. GridSearchCV

GridSearchCV tries **every possible combination** of the specified hyperparameter values.

Example:

```python
param_grid = {
    "max_depth": [2, 3, 5, 10],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}
```

Total combinations:

`4 × 3 × 3 = 36`

With `cv=5`, each combination is evaluated using 5-fold cross-validation.

Total model fits:

`36 × 5 = 180`

## 3. RandomizedSearchCV

RandomizedSearchCV randomly samples a specified number of combinations instead of trying all possible combinations.

For example:

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import RandomizedSearchCV

model = DecisionTreeClassifier(random_state=42)

param_grid = {
    "max_depth": [2, 3, 5, 10],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_grid,
    n_iter=5,
    cv=5,
    scoring="f1",
    random_state=42
)

random_search.fit(X_train, y_train)

print(random_search.best_params_)
print(random_search.best_score_)
```

Important parameters:

- `n_iter=5`: Sample and evaluate 5 hyperparameter combinations.
- `cv=5`: Evaluate each combination using 5-fold cross-validation.
- `scoring="f1"`: Use F1 score to compare model performance.
- `random_state=42`: Makes the random sampling reproducible.
- `best_params_`: Returns the best combination found.
- `best_score_`: Returns its best average cross-validation score.

Total model fits:

`5 × 5 = 25`

## 4. GridSearchCV vs RandomizedSearchCV

| GridSearchCV | RandomizedSearchCV |
|---|---|
| Tries every combination | Samples a limited number of combinations |
| More exhaustive | Usually faster for large search spaces |
| Suitable for smaller search spaces | Suitable for larger search spaces |
| Can require more computation | Computation controlled by `n_iter` |

RandomizedSearchCV does not guarantee finding the absolute best combination. It reduces search time by testing fewer combinations.

## 5. Important: Cross-validation and Test Data

- Hyperparameter tuning is performed using training data.
- Cross-validation evaluates different parameter combinations within the training data.
- The test dataset must remain untouched during tuning.
- After selecting the best parameters, evaluate the final model on the test dataset.

## Key Takeaways

1. Hyperparameter tuning helps find suitable model settings.
2. GridSearchCV tests every specified combination.
3. RandomizedSearchCV samples a limited number of combinations.
4. `n_iter` controls the number of sampled combinations.
5. `cv` controls the number of cross-validation folds.
6. Use `best_params_` to retrieve the best settings found.

**Interview answer:**

GridSearchCV performs an exhaustive search over all specified hyperparameter combinations, whereas RandomizedSearchCV samples a fixed number of combinations to reduce computation time. Both use cross-validation to evaluate model performance.
