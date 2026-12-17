import joblib

# Load trained model
model = joblib.load("model.pkl")

# Test input
cpu = 80
memory = 85
file_changes = 65
network = 75

# Prediction
result = model.predict([[cpu, memory, file_changes, network]])

if result[0] == 1:
    print("⚠️ RANSOMWARE DETECTED!")
else:
    print("✅ SYSTEM NORMAL")