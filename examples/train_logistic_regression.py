import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / 'src'))

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from logistic_regression import train_model

X, y = make_classification(n_samples=500, n_features=10, n_informative=6, n_redundant=0, random_state=42)
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y.reshape(-1, 1), test_size=0.2, random_state=42)

# The implementation expects features x examples.
X_train = X_train.T
X_test = X_test.T
Y_train = y_train.T
Y_test = y_test.T

result = train_model(X_train, Y_train, X_test, Y_test, num_iterations=2000, learning_rate=0.01, print_cost=True)
print(f"Train accuracy: {result.train_accuracy:.2f}%")
print(f"Test accuracy: {result.test_accuracy:.2f}%")
