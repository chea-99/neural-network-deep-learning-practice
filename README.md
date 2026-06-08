# Neural Network & Deep Learning Practice

This repository combines my neural-network practice exercises into one clean, GitHub-ready project. It shows my implementation of core deep learning building blocks from scratch using NumPy: logistic regression, a one-hidden-layer neural network, and a fully connected deep neural network.

> Note: This is a learning/practice repository. The code is rewritten and organized as a standalone project so it can be read, reused, and improved without depending on course autograders or private datasets.

## What I implemented

### 1. Logistic Regression with a Neural Network Mindset
- Sigmoid activation
- Parameter initialization
- Forward propagation
- Binary cross-entropy cost
- Backward propagation
- Gradient descent optimization
- Prediction function

### 2. Neural Network with One Hidden Layer
- Layer-size setup
- Parameter initialization
- Forward propagation using `tanh` and `sigmoid`
- Cost computation
- Backward propagation
- Parameter update
- Training loop

### 3. Deep L-Layer Neural Network
- Deep parameter initialization
- Linear forward step
- Linear + activation forward step
- Full forward propagation: `[LINEAR -> RELU] x (L-1) -> LINEAR -> SIGMOID`
- Cross-entropy cost
- Linear backward step
- Linear + activation backward step
- Full backward propagation
- Gradient descent update

## Project structure

```text
nn-deep-learning-practice/
├── README.md
├── requirements.txt
├── .gitignore
├── PROJECT_SUMMARY.md
├── src/
│   ├── activations.py
│   ├── logistic_regression.py
│   ├── shallow_nn.py
│   └── deep_nn.py
├── examples/
│   ├── train_logistic_regression.py
│   ├── train_shallow_nn.py
│   └── train_deep_nn.py
└── notebooks/
    └── neural_network_practice_portfolio.ipynb
```

## How to run

1. Clone the repository.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run example training scripts:

```bash
python examples/train_logistic_regression.py
python examples/train_shallow_nn.py
python examples/train_deep_nn.py
```

Or open the notebook:

```bash
jupyter notebook notebooks/neural_network_practice_portfolio.ipynb
```

## Skills demonstrated

- NumPy vectorization
- Matrix-shape reasoning
- Forward propagation
- Backward propagation
- Gradient descent
- Activation functions
- Binary classification
- Building neural networks from scratch
- Organizing machine learning practice into reusable modules

## Possible future improvements

- Add mini-batch gradient descent
- Add regularization and dropout
- Add Adam optimization
- Add TensorFlow/PyTorch version
- Add experiment tracking and model comparison table
- Add image classification with a public dataset
