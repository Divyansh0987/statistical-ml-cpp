import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

df_001 = pd.read_csv("data/lr-loss-0.01.csv")
df_0001 = pd.read_csv("data/lr-loss-0.001.csv")
df_0005 = pd.read_csv("data/lr-loss-0.005.csv")
df_00001 = pd.read_csv("data/lr-loss-0.0001.csv")
df_00005 = pd.read_csv("data/lr-loss-0.0005.csv")

df_001 = df_001.dropna()
df_0001 = df_0001.dropna()
df_0005 = df_0005.dropna()
df_00001 = df_00001.dropna()
df_00005 = df_00005.dropna()

# Converging Plot
plt.plot(df_0001["iteration"], df_0001["loss"], label="η=0.001")
plt.plot(df_00001["iteration"], df_00001["loss"], label="η=0.0001")
plt.plot(df_00005["iteration"], df_00005["loss"], label="η=0.0005")
plt.xlabel("Iterations")
plt.ylabel("MSE Loss")
plt.ylim((0, 0.1))
plt.legend()
plt.savefig("plots/lr_loss_curve-converging.png", dpi=300)
plt.close()

# Converging Plot (Zoomed in)
plt.plot(df_0001["iteration"], df_0001["loss"], label="η=0.001")
plt.plot(df_00001["iteration"], df_00001["loss"], label="η=0.0001")
plt.plot(df_00005["iteration"], df_00005["loss"], label="η=0.0005")
plt.xlabel("Iterations")
plt.ylabel("MSE Loss")
plt.ylim((0, 0.025))
plt.legend()
plt.savefig("plots/lr_loss_curve-converging-zoomin.png", dpi=300)
plt.close()

# Diverging Plot
plt.plot(df_0005["iteration"], df_0005["loss"], label="η=0.005")
plt.plot(df_001["iteration"], df_001["loss"], label="η=0.01")
plt.xlabel("Iterations")
plt.ylabel("MSE Loss")
plt.legend()
plt.savefig("plots/lr_loss_curve-diverging.png", dpi=300)
plt.close()
