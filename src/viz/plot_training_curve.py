import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("experiments/runs.csv")

plt.figure(figsize=(7,5))
plt.plot(df["epoch"], df["train_loss"], label="Train Loss", linewidth=2)
plt.plot(df["epoch"], df["val_loss"], label="Val Loss", linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Train vs Validation Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("reports/figures/loss_curve_manual.png", bbox_inches="tight")
plt.show()
