import numpy as np
from sklearn.linear_model import SGDClassifier

# --- 1. Generate a synthetic dataset ---
np.random.seed(42)
num_samples = 100
X = np.random.rand(num_samples, 2) * 10
y = (X[:, 0] + X[:, 1] > 10).astype(int) # Simple linear separation: X0+X1 > 10 is class 1, else class 0

# --- 2. Introduce a "sensitive" data point that contradicts the general pattern ---
# This point (9,9) would normally be classified as 1 (since 9+9=18 > 10).
# We assign it a 'sensitive' label of 0 to demonstrate the model learning an exception.
sensitive_X = np.array([[9.0, 9.0]])
sensitive_y = np.array([0]) # This is the "private" or "to-be-forgotten" label

print("--- Initial Setup ---")
print(f"Sensitive data point: X={sensitive_X[0]}, assigned Y={sensitive_y[0]}")
print(f"General rule for {sensitive_X[0]} would be Y=1 (since {sensitive_X[0][0]} + {sensitive_X[0][1]} > 10)")
print("-" * 20)

# --- 3. Phase 1: Train a model *with* the sensitive data point ---
# Combine original data with the sensitive data
X_train_with_sensitive = np.vstack((X, sensitive_X))
y_train_with_sensitive = np.hstack((y, sensitive_y))

# Initialize and train the model
# Using log_loss for probabilities, max_iter for convergence
model_with_sensitive = SGDClassifier(loss='log_loss', max_iter=1000, tol=1e-3, random_state=42)
model_with_sensitive.fit(X_train_with_sensitive, y_train_with_sensitive)

print("--- Model Trained WITH Sensitive Data (Learned the Exception) ---")
# Predict on the sensitive data point using the model that learned it
prediction_with_sensitive = model_with_sensitive.predict(sensitive_X)
probability_with_sensitive = model_with_sensitive.predict_proba(sensitive_X)[0]

print(f"Model (with sensitive data) predicts for {sensitive_X[0]}: Class {prediction_with_sensitive[0]}")
print(f"Probabilities: {probability_with_sensitive}")
# Expect prediction_with_sensitive to be sensitive_y[0] (0) with some confidence, showing it learned the exception.
print(f"Did the model 'remember' the sensitive point's specific label? "
      f"{'Yes' if prediction_with_sensitive[0] == sensitive_y[0] else 'No (unexpected)'}")
print("-" * 20)

# --- 4. Phase 2: Simulate "Forgetting" by retraining without the sensitive data point ---
# Create a new dataset *without* the sensitive data point.
# This represents removing the private data from the training set.
X_forgotten = X
y_forgotten = y

# Initialize and train a *new* model from scratch on the "forgotten" dataset.
# This simulates the most common practical approach to "unlearning" for simple cases: retraining from scratch.
# The model now only sees the general pattern, not the specific exception.
model_forgotten = SGDClassifier(loss='log_loss', max_iter=1000, tol=1e-3, random_state=42)
model_forgotten.fit(X_forgotten, y_forgotten)

print("--- Model Retrained WITHOUT Sensitive Data (Simulated Forgetting) ---")
# Predict on the *same* sensitive data point using the model that has "forgotten" it
prediction_forgotten = model_forgotten.predict(sensitive_X)
probability_forgotten = model_forgotten.predict_proba(sensitive_X)[0]

print(f"Model (without sensitive data) predicts for {sensitive_X[0]}: Class {prediction_forgotten[0]}")
print(f"Probabilities: {probability_forgotten}")

# Compare predictions to show the effect of forgetting
print(f"Did the model 'forget' the sensitive point's specific label? "
      f"{'Yes' if prediction_forgotten[0] != sensitive_y[0] else 'No (its influence was not fully removed)'}")
print("\nExplanation:")
print("The first model was trained with a 'sensitive' data point that contradicted the general pattern,")
print("and it learned to classify this point according to its sensitive label.")
print("The second model was trained on data *excluding* this sensitive point.")
print("As a result, it reverted to the general pattern and now classifies the sensitive point differently,")
print("demonstrating how removing data from the training set can lead to 'forgetting' that specific information.")
print("This simulates the concept of purposeful forgetting in AI models for privacy or ethical reasons.")
