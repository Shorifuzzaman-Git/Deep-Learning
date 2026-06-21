import numpy as np
import pandas as pd


data = pd.read_csv("data.csv")

#Remove useless columns
data = data.drop(columns=["id", "Unnamed: 32"], errors="ignore")

data["diagnosis"] = data["diagnosis"].map({"M": 1, "B": 0})

X = data.drop("diagnosis", axis=1).values
y = data["diagnosis"].values

#Normalize
X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)


weights = np.zeros(X.shape[1])
bias = 0

lr = 0.1
epochs = 1000

total_error = 0
for epoch in range(epochs):
    
    total_error = 0
    for i in range(len(X)):
        #Forward pass
        z = np.dot(X[i], weights) + bias
        y_pred = 1 if z >= 0 else 0

        #Error
        error = y[i] - y_pred
        total_error += abs(error)

        #Weight update
        weights += lr * error * X[i]
        bias += lr * error

    # print("Epoch", epoch + 1, "Total Error:", total_error)


y_pred = []

for i in range(len(X)):
    output = np.dot(X[i], weights) + bias
    y_pred.append(1 if output >= 0 else 0)
    # pred=1 if output >= 0 else 0
    # print(f"X={X[i]}  y={pred}")

y_pred = np.array(y_pred)
accuracy = np.mean(y_pred == y)
print("Total error :", total_error)
print("Final Accuracy:", accuracy)