import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / 'src'))

from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

from deep_nn import train_model

X, y = make_moons(n_samples=500, noise=0.2, random_state=7)
X = StandardScaler().fit_transform(X).T
Y = y.reshape(1, -1)

layer_dims = [X.shape[0], 10, 5, 1]
result = train_model(X, Y, layer_dims, num_iterations=3000, learning_rate=0.05, print_cost=True)
print(f"Training accuracy: {result.train_accuracy:.2f}%")
