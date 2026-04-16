import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("student_data.csv")

# Input and output
X = data[['Assignment', 'Attendance']]
y = data['Final_Grade']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# User input
print("Enter student details:")

assignment = float(input("Assignment Score: "))
attendance = float(input("Attendance (%): "))

# Prediction
input_data = np.array([[assignment, attendance]])
prediction = model.predict(input_data)

print(f"\nPredicted Final Grade: {prediction[0]:.2f}")

# Accuracy
accuracy = model.score(X_test, y_test)
print(f"Model Accuracy: {accuracy*100:.2f}%")