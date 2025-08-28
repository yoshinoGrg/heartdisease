import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle
import sys

# Set the default encoding to utf-8 for stdout
sys.stdout.reconfigure(encoding='utf-8')

# Load dataset
data = pd.read_csv(r"C:\Users\Asus\OneDrive\Documents\vivoibook\OneDrive\Pictures\Desktop\templates\heart.csv")

# Features and target
X = data.drop('HeartDisease', axis=1)
y = data['HeartDisease']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save the model to model.pkl
with open('model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("✅ Model trained & saved as model.pkl")
