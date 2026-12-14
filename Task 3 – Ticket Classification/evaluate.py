
# AI-assisted (ChatGPT), checked by me.

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

from tickets import train_and_evaluate, top_words, CATEGORIES

# Load dataset
df = pd.read_csv("data/tickets.csv")

# Train and evaluate
model, metrics, X_test, y_test = train_and_evaluate(df)

y_pred = model.predict(X_test)

print("Evaluation Metrics:", metrics)
print("\nTop 5 Words per Category:")

for category in CATEGORIES:
    print(category, ":", top_words(model, category, 5))

# Generate confusion matrix
os.makedirs("out", exist_ok=True)

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    labels=CATEGORIES,
    xticks_rotation=45
)

plt.title("Task 3 - Ticket Classification")
plt.tight_layout()
plt.savefig("out/task3_confusion_matrix.png")
plt.show()

print("\nConfusion matrix saved in out/task3_confusion_matrix.png")
