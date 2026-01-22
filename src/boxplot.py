from sklearn.datasets import fetch_california_housing
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load California Housing dataset
housing = fetch_california_housing(as_frame=True)

# Features + target as a single DataFrame
df = housing.frame

plt.figure(figsize=(10, 6))
df["Median"].plot(kind="box")

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("../figs/boxplot.png")
plt.close()

