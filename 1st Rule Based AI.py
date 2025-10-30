import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt

# Load your weather dataset
df = pd.read_csv('TNweather_1.8M.csv')

# Rule-based AI for predicting rain
def raincheck(row):
    score = 0
    
    # Temperature: cooler temperatures often accompany rain
    if row["temperature_2m"] < 20:
        score += 2
    elif row["temperature_2m"] < 25:
        score += 1

    # Humidity: high humidity increases rain likelihood
    if row["relative_humidity_2m"] > 85:
        score += 3
    elif row["relative_humidity_2m"] > 70:
        score += 2
    elif row["relative_humidity_2m"] > 60:
        score += 1

    # Pressure: lower surface pressure tends to bring rain
    if row["surface_pressure"] < 1005:
        score += 3
    elif row["surface_pressure"] < 1010:
        score += 2
    elif row["surface_pressure"] < 1015:
        score += 1

    # Wind speed: moderate winds can carry rain
    if row["wind_speed_10m"] > 15:
        score += 1

    # Cloud cover: more clouds = higher chance of rain
    if row["cloud_cover"] > 80:
        score += 3
    elif row["cloud_cover"] > 60:
        score += 2
    elif row["cloud_cover"] > 40:
        score += 1

    # Final score → classify rain likelihood
    if score >= 8:
        return "Very Likely Rain"
    elif score >= 6:
        return "Likely Rain"
    elif score >= 4:
        return "Possible Rain"
    else:
        return "Unlikely Rain"


# Apply the rule-based model
df["RainRisk"] = df.apply(raincheck, axis=1)

# Plot the counts of each rain risk level
rain_counts = df["RainRisk"].value_counts()
rain_counts.plot.bar(x="Rain Risk Level", y="Count", color="skyblue")
plt.title("Rain Prediction Risk Levels")
plt.xlabel("Rain Risk Level")
plt.ylabel("Count")
plt.show()

# Convert rain risk to binary prediction (1 = rain likely)
def classrain(risk):
    if risk in ["Very Likely Rain", "Likely Rain"]:
        return 1
    else:
        return 0

df["Predicted_Rain"] = df["RainRisk"].apply(classrain)

# Convert actual rain column (mm) to binary
df["rain_flag"] = df["rain"].apply(lambda x: 1 if x > 0 else 0)

# True and predicted labels
y_true = df["rain_flag"]
y_pred = df["Predicted_Rain"]

# Evaluate the rule-based AI
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

print(f"Accuracy:  {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")
print(f"F1 Score:  {f1:.3f}")

metrics = ["accuracy", "precision", "recall", "f1"]
values = [accuracy, precision, recall, f1]

plt.figure(figsize=(7, 5))
bars = plt.bar(metrics, values)

# Guided By AI to show a graph of Metric Scoresfor bar in bars:
for bar in bars:
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
             f"{bar.get_height():.2f}", ha='center', fontsize=10, fontweight='bold')


plt.ylim(0, 1)  
plt.title("Model Evaluation Metrics", fontsize=14, fontweight='bold')
plt.xlabel("Metrics")
plt.ylabel("Score")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()