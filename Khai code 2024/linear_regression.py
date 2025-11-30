import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def closed_form_linear_regression(X, y):
    # TODO: implement the closed form solution
    return np.linalg.pinv(X.T @ X) @ X.T @ y

with open("ex1data2.txt") as f:
    data = f.read()

house_price = []
for line in data.split("\n"):
    if line:
        area, n_bedrooms, price = line.split(",")
        house_price.append([int(area), int(n_bedrooms), np.round(float(price)/1000, 0).astype(int)])

df = pd.DataFrame(house_price, columns=["area", "n_bedrooms", "price"])
# scale the features
mean = df.mean()
std = df.std()

normalized_df = (df - mean) / std
normalized_df.head()

X = normalized_df["area"].values.reshape(-1, 1)
X_b = np.c_[np.ones((len(X), 1)), X]
y = normalized_df["price"].values.reshape(-1, 1)

theta = closed_form_linear_regression(X_b, y)
b, w = theta[0], theta[1]
print(f'The formula for the regression line is y = {b[0]:.2f} + {w[0]:.2f}x')

# rescale the features for plotting
x = np.linspace(-2, 4, 100)
y = b + w * x
x = x * std["area"] + mean["area"]
y = y * std["price"] + mean["price"]

plt.scatter(df["area"], df["price"], c="blue", marker="x", label="Data points")
plt.plot(x, y, c="red", label=f"Closed-form solution")
plt.xlabel("Area (sq ft)")
plt.ylabel("Price ($1000)")
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()