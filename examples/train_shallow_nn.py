import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / 'src'))

import numpy as np
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

from shallow_nn import train_model

X, y = make_moons(n_samples=400, noise=0.2, random_state=42)
X = StandardScaler().fit_transform(X).T
Y = y.reshape(1, -1)

result = train_model(X, Y, n_h=6, num_iterations=10000, learning_rate=1.2, print_cost=True)
print(f"Training accuracy: {result.train_accuracy:.2f}%")
