# classifier.py
#
# Use the skeleton below for the classifier and insert your code here.

import numpy as np
import matplotlib.pyplot as plt


class Classifier:
    def __init__(self):
        self.W = None
        self.no_of_actions = 4
        self.learning_rate = 0.01
        self.n_epochs = 1000

    def reset(self):
        pass

    def fit(self, data, target):
        X = np.array(data)
        y = np.array(target)
        X_aug = np.hstack((np.ones((X.shape[0], 1)), X))
        Y = np.eye(self.no_of_actions)[y]
        W = np.zeros((X_aug.shape[1], self.no_of_actions))

        learning_curve = []
        for epoch in range(self.n_epochs):
            # Forward pass
            score = X_aug @ W
            loss = np.mean(np.square(score - Y))
            learning_curve.append(loss)
            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch + 1}, Loss: {loss:.4f}")

            # Backward pass
            grad = (X_aug.T @ (score - Y)) * 2 / X_aug.shape[0]
            W -= self.learning_rate * grad

        self.W = W
        # plt.plot(learning_curve)
        # plt.xlabel("Epoch")
        # plt.ylabel("Loss")
        # plt.title("Learning Curve")
        # plt.grid(True)
        # plt.show()

    def predict(self, data, legal=None):
        X = np.array(data).reshape(1, len(data))
        ones = np.ones((X.shape[0], 1))
        X_aug = np.hstack((ones, X))
        score = X_aug @ self.W
        return np.argmax(score, axis=1).item()


def loadData(filepath):
    # open datafile, extract content into an array, and close.
    with open(filepath, "r") as f:
        lines = f.readlines()
    # Now extract data, which is in the form of strings, into an
    # array of numbers, and separate into matched data and target
    # variables.
    data, target = [], []
    for line in lines:
        line = [int(c) for c in line if c >= "0" and c <= "9"]
        data.append(line[:-1])
        target.append(line[-1])
    return data, target


if __name__ == "__main__":
    data, target = loadData("good-moves.txt")
    print(f"Data shape: {np.shape(data)}")
    print(f"Target shape: {np.shape(target)}")

    # np.random.seed(42)
    n = len(data)
    indices = np.random.permutation(n)
    split_idx = int(0.9 * n)

    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]

    X_train = [data[i] for i in train_idx]
    y_train = [target[i] for i in train_idx]
    X_test = [data[i] for i in test_idx]
    y_test = [target[i] for i in test_idx]

    classifier = Classifier()
    classifier.fit(X_train, y_train)
    print(f"Classifier W shape: {np.shape(classifier.W)}")

    # Visualize the classifier weights (W) in a 2D graph
    import matplotlib.pyplot as plt

    W = classifier.W  # Shape: (num_features+1, num_classes)
    plt.figure(figsize=(8, 4))
    for i in range(W.shape[1]):
        plt.plot(W[:, i], marker="o", label=f"Class {i}")
    plt.xlabel("Weight Index (including bias at 0)")
    plt.ylabel("Weight Value")
    plt.title("Classifier Weights Visualization")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    y_pred = [classifier.predict(x) for x in X_test]
    print(f"y_pred: {y_pred}")
    print(f"y_test: {y_test}")
    print(f"y_pred == y_test: {y_pred == y_test}")
    accuracy = np.mean(np.array(y_pred) == np.array(y_test))
    print(f"Accuracy: {accuracy:.4f}")
