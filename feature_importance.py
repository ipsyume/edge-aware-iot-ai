import os
import matplotlib.pyplot as plt
import numpy as np

def plot_importance(model, feature_names):
   
    os.makedirs("outputs/plots", exist_ok=True)

    importances = model.feature_importances_
    order = np.argsort(importances)[::-1]

    plt.figure(figsize=(6, 4))
    plt.bar([feature_names[i] for i in order], importances[order])
    plt.title("Feature Importance (Explainable AI)")
    plt.ylabel("Importance")
    plt.tight_layout()
    plt.savefig("outputs/plots/feature_importance.png")
    plt.close()
