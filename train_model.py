import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Read dataset
data = pd.read_csv("dataset.csv")

# Input Features
X = data[["Area", "Bedrooms", "Bathrooms", "Age"]]

# Target
y = data["Price"]

# Train Model
model = LinearRegression()
model.fit(X, y)

# Save Model
joblib.dump(model, "house_model.pkl")

print("Model trained and saved successfully!")

# Test Prediction
test_data = pd.DataFrame(
    [[1600, 3, 2, 4]],
    columns=["Area", "Bedrooms", "Bathrooms", "Age"]
)

prediction = model.predict(test_data)

print("Predicted Price:", prediction[0])