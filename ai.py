import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Create a small student dataset
data = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8, 2, 5, 7, 9],
    "attendance": [60, 65, 70, 75, 80, 85, 90, 95, 62, 82, 91, 97],
    "previous_score": [40, 45, 50, 55, 60, 65, 70, 80, 42, 62, 72, 85],
    "passed": [0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1]
}

# Convert data into a DataFrame
df = pd.DataFrame(data)

# Input features
X = df[["study_hours", "attendance", "previous_score"]]

# Target variable
y = df["passed"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Create the machine learning model
model = DecisionTreeClassifier(random_state=42)

# Train the model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print("Student Performance Predictor")
print("--------------------------------")
print(f"Model Accuracy: {accuracy:.2f}")

# Predict a new student's result
new_student = [[6, 88, 68]]
prediction = model.predict(new_student)

if prediction[0] == 1:
    print("Prediction: Student is likely to PASS")
else:
    print("Prediction: Student is likely to FAIL")
          