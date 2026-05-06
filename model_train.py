import joblib
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Loads or creates a dataset for this project (MNIST)
def train():
    print("Loading MNIST dataset...")
    # Fetching the MNIST dataset (70,000 images of 28x28)
    mnist = fetch_openml('mnist_784', version=1, as_frame=False)
    X, y = mnist.data / 255., mnist.target

    # Scale and split into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Trains a scikit-learn model
    # Using Multi-layer Perceptron (Neural Network) for digit classification
    print("Training model (MLPClassifier)...")
    clf = MLPClassifier(hidden_layer_sizes=(50,), max_iter=20, alpha=1e-4,
                        solver='sgd', verbose=10, random_state=1,
                        learning_rate_init=.1)

    clf.fit(X_train, y_train)

    # Prints accuracy at the end
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model accuracy: {accuracy * 100:.2f}%")

    # Saves the trained model as model.pkl using joblib
    print("Saving model to model.pkl...")
    joblib.dump(clf, 'model.pkl')

if __name__ == "__main__":
    train()
