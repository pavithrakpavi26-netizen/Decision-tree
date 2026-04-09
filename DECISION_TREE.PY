# Step 1: Import libraries
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

# Step 2: Create dataset
X, y = make_moons(n_samples=300, noise=0.25, random_state=42)

# Step 3: Visualize dataset
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis')
plt.title("Make Moons Dataset")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

# Step 4: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Step 5: Train Decision Tree model
model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Step 6: Predictions
y_pred = model.predict(X_test)

# Step 7: Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Step 8: Visualize Decision Tree
plt.figure(figsize=(12,8))
plot_tree(model, filled=True)
plt.title("Decision Tree Visualization")
plt.show()