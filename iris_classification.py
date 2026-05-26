import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

plt.rcParams.update({
    "figure.facecolor": "#0f0f1a",
    "axes.facecolor":   "#1a1a2e",
    "axes.edgecolor":   "#444466",
    "axes.labelcolor":  "#c8c8e0",
    "xtick.color":      "#c8c8e0",
    "ytick.color":      "#c8c8e0",
    "text.color":       "#e0e0ff",
    "grid.color":       "#2a2a4a",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "font.family":      "DejaVu Sans",
    "font.size":        11,
})

PALETTE   = ["#7c3aed", "#06b6d4", "#10b981"]
SPECIES   = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
NICE_NAME = {"Iris-setosa": "Setosa",
             "Iris-versicolor": "Versicolor",
             "Iris-virginica": "Virginica"}

print("\n" + "="*60)
print("  1 >  LOADING & EXPLORING DATA")
print("="*60)

df = pd.read_csv("Iris.csv")
df.drop(columns=["Id"], inplace=True)

print(f"\n  Shape       : {df.shape}  (rows x cols)")
print(f"  Features    : {list(df.columns[:-1])}")
print(f"  Target      : {df['Species'].unique()}")
print(f"\n  Class distribution:\n{df['Species'].value_counts().to_string()}")
print(f"\n  Missing values: {df.isnull().sum().sum()}")
print("\n  Statistical Summary:")
print(df.describe().round(2).to_string())

features  = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
pretty    = ["Sepal Length (cm)", "Sepal Width (cm)", "Petal Length (cm)", "Petal Width (cm)"]
color_map = {sp: PALETTE[i] for i, sp in enumerate(SPECIES)}

print("  Generating visualisations ...")

fig, axes = plt.subplots(4, 4, figsize=(14, 12))
fig.suptitle("Iris - Pairplot (feature interactions)", fontsize=15, y=1.01,
             color="#e0e0ff", fontweight="bold")

for r, (fr, pr) in enumerate(zip(features, pretty)):
    for c, (fc, pc) in enumerate(zip(features, pretty)):
        ax = axes[r][c]
        if r == c:
            for sp, col in color_map.items():
                vals = df[df["Species"] == sp][fr]
                vals.plot.kde(ax=ax, color=col, linewidth=2)
            ax.set_ylabel("")
        else:
            for sp, col in color_map.items():
                sub = df[df["Species"] == sp]
                ax.scatter(sub[fc], sub[fr], c=col, alpha=0.6,
                           edgecolors="none", s=25)
        if r == 3: ax.set_xlabel(pc, fontsize=8)
        else:      ax.set_xlabel("")
        if c == 0: ax.set_ylabel(pr, fontsize=8)
        else:      ax.set_ylabel("")

legend_patches = [mpatches.Patch(color=PALETTE[i], label=NICE_NAME[sp])
                  for i, sp in enumerate(SPECIES)]
fig.legend(handles=legend_patches, loc="upper right",
           framealpha=0.3, fontsize=10)
plt.tight_layout()
plt.savefig("plot_01_pairplot.png", dpi=130, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()

fig, axes = plt.subplots(1, 4, figsize=(16, 5))
fig.suptitle("Iris - Feature Distributions per Species",
             fontsize=14, color="#e0e0ff", fontweight="bold")

for ax, feat, label in zip(axes, features, pretty):
    data_by_sp = [df[df["Species"] == sp][feat].values for sp in SPECIES]
    bp = ax.boxplot(data_by_sp, patch_artist=True,
                    medianprops=dict(color="white", linewidth=2),
                    whiskerprops=dict(color="#888ab0"),
                    capprops=dict(color="#888ab0"),
                    flierprops=dict(marker="o", markerfacecolor="#ff6b6b",
                                   markersize=4, alpha=0.6))
    for patch, col in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    ax.set_title(label, fontsize=10, color="#c8c8e0")
    ax.set_xticklabels(["Setosa", "Versicolor", "Virginica"], fontsize=8)

plt.tight_layout()
plt.savefig("plot_02_boxplots.png", dpi=130, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()

fig, ax = plt.subplots(figsize=(7, 5))
corr = df[features].corr()
sns.heatmap(corr, ax=ax, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, linecolor="#0f0f1a",
            cbar_kws={"shrink": 0.8},
            annot_kws={"size": 10})
ax.set_title("Feature Correlation Matrix", fontsize=13,
             color="#e0e0ff", fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig("plot_03_correlation.png", dpi=130, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()

print("\n" + "="*60)
print("  3 >  PREPROCESSING")
print("="*60)

X = df[features].values
y = df["Species"].values

le    = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print(f"\n  Train samples  : {X_train.shape[0]}")
print(f"  Test  samples  : {X_test.shape[0]}")
print(f"  Feature scaling: StandardScaler applied")

print("\n" + "="*60)
print("  4 >  TRAINING MODELS")
print("="*60)

models = {
    "Logistic Regression":    LogisticRegression(max_iter=200, random_state=42),
    "K-Nearest Neighbors":    KNeighborsClassifier(n_neighbors=5),
    "Random Forest":          RandomForestClassifier(n_estimators=100, random_state=42),
    "Support Vector Machine": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42),
}

cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

print(f"\n  {'Model':<28}  {'CV Accuracy':>11}  {'Test Accuracy':>13}")
print("  " + "-"*55)

for name, model in models.items():
    cv_scores = cross_val_score(model, X_train_s, y_train, cv=cv, scoring="accuracy")
    model.fit(X_train_s, y_train)
    y_pred   = model.predict(X_test_s)
    test_acc = accuracy_score(y_test, y_pred)

    results[name] = {
        "model":    model,
        "cv_mean":  cv_scores.mean(),
        "cv_std":   cv_scores.std(),
        "test_acc": test_acc,
        "y_pred":   y_pred,
    }
    print(f"  {name:<28}  {cv_scores.mean()*100:>7.2f}% +/-{cv_scores.std()*100:.2f}"
          f"  {test_acc*100:>10.2f}%")

best_name = max(results, key=lambda n: results[n]["test_acc"])
best      = results[best_name]

print("\n" + "="*60)
print(f"  5 >  BEST MODEL: {best_name.upper()}")
print("="*60)
print(f"\n  Test Accuracy : {best['test_acc']*100:.2f}%")
print(f"\n  Classification Report:\n")
print(classification_report(
    y_test, best["y_pred"],
    target_names=le.classes_,
    digits=4
))

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("Confusion Matrices - All Models", fontsize=14,
             color="#e0e0ff", fontweight="bold")

for ax, (name, res) in zip(axes.flat, results.items()):
    cm   = confusion_matrix(y_test, res["y_pred"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Setosa", "Versicolor", "Virginica"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{name}\n(Acc: {res['test_acc']*100:.1f}%)",
                 color="#e0e0ff", fontsize=10)

plt.tight_layout()
plt.savefig("plot_04_confusion_matrices.png", dpi=130, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()

model_names = list(results.keys())
cv_means    = [results[n]["cv_mean"]*100 for n in model_names]
test_accs   = [results[n]["test_acc"]*100 for n in model_names]
short_names = ["Log. Reg.", "KNN", "Rand. Forest", "SVM"]

x = np.arange(len(model_names))
w = 0.35

fig, ax = plt.subplots(figsize=(10, 5))
b1 = ax.bar(x - w/2, cv_means,  w, label="CV Accuracy (5-fold)",
            color="#7c3aed", alpha=0.85, zorder=3)
b2 = ax.bar(x + w/2, test_accs, w, label="Test Accuracy",
            color="#06b6d4", alpha=0.85, zorder=3)

for bar in list(b1) + list(b2):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.3,
            f"{bar.get_height():.1f}%",
            ha="center", va="bottom", fontsize=9, color="#e0e0ff")

ax.set_ylim(80, 105)
ax.set_xticks(x)
ax.set_xticklabels(short_names, fontsize=10)
ax.set_ylabel("Accuracy (%)", fontsize=11)
ax.set_title("Model Performance Comparison", fontsize=13,
             color="#e0e0ff", fontweight="bold")
ax.legend(fontsize=10, framealpha=0.3)
ax.grid(axis="y", zorder=0)
plt.tight_layout()
plt.savefig("plot_05_model_comparison.png", dpi=130, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()

rf_model    = results["Random Forest"]["model"]
importances = rf_model.feature_importances_
indices     = np.argsort(importances)[::-1]

fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(range(4), importances[indices],
              color=["#7c3aed", "#06b6d4", "#10b981", "#f59e0b"],
              alpha=0.85, zorder=3)
ax.set_xticks(range(4))
ax.set_xticklabels([pretty[i] for i in indices], fontsize=10)
ax.set_ylabel("Importance", fontsize=11)
ax.set_title("Random Forest - Feature Importance", fontsize=13,
             color="#e0e0ff", fontweight="bold")
for bar, imp in zip(bars, importances[indices]):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.005,
            f"{imp:.3f}", ha="center", va="bottom",
            fontsize=9, color="#e0e0ff")
ax.grid(axis="y", zorder=0)
plt.tight_layout()
plt.savefig("plot_06_feature_importance.png", dpi=130, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()

print("\n" + "="*60)
print("  8 >  SAMPLE PREDICTIONS (best model)")
print("="*60)

new_flowers = np.array([
    [5.1, 3.5, 1.4, 0.2],
    [6.0, 2.9, 4.5, 1.5],
    [6.7, 3.1, 5.6, 2.4],
])

new_scaled   = scaler.transform(new_flowers)
predictions  = best["model"].predict(new_scaled)
pred_species = le.inverse_transform(predictions)

print(f"\n  {'Sepal L':>8} {'Sepal W':>8} {'Petal L':>8} {'Petal W':>8}   {'Predicted Species'}")
print("  " + "-"*60)
for flower, sp in zip(new_flowers, pred_species):
    print(f"  {flower[0]:>8.1f} {flower[1]:>8.1f} {flower[2]:>8.1f} "
          f"{flower[3]:>8.1f}   {sp}")

print("\n" + "="*60)
print("  [DONE] Summary")
print("="*60)
print(f"""
  Best Model   : {best_name}
  Test Accuracy: {best['test_acc']*100:.2f}%

  Saved plots:
    plot_01_pairplot.png
    plot_02_boxplots.png
    plot_03_correlation.png
    plot_04_confusion_matrices.png
    plot_05_model_comparison.png
    plot_06_feature_importance.png
""")
