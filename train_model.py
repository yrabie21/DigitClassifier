import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load built-in digits dataset (8x8 grayscale images of digits 0-9)
digits = load_digits()
X = digits.data
y = digits.target

# Split data into train/test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the MLP model
model = MLPClassifier(hidden_layer_sizes=(64,), activation='relu', max_iter=500, random_state=1)
model.fit(X_train, y_train)

# Evaluate the model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.2f}%")

# Save the model to a file
joblib.dump(model, 'mlp_model.pkl')
print("Model saved to 'mlp_model.pkl'")
