from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore")

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RESULTS_DIR / "combined_amr_data.csv")
network_metrics = pd.read_csv(RESULTS_DIR / "network_metrics.csv")

df_ml = df[df["Resistant Phenotype"].isin(["Resistant", "Susceptible"])].copy()
df_ml["label"] = (df_ml["Resistant Phenotype"] == "Resistant").astype(int)

group_col = next(
    (c for c in ["Genome ID", "Genome Name"] if c in df_ml.columns),
    None,
)
if group_col is None:
    raise ValueError("Expected 'Genome ID' or 'Genome Name' column for group-aware splitting.")

groups = df_ml[group_col].astype(str).values
y_all = df_ml["label"].values

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(df_ml, y_all, groups=groups))

train_df = df_ml.iloc[train_idx].copy()
test_df = df_ml.iloc[test_idx].copy()

def build_features(tr_df: pd.DataFrame, te_df: pd.DataFrame, net_df: pd.DataFrame):
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    cat_cols = ["Organism", "Antibiotic", "Interface"]
    tr_cats = enc.fit_transform(tr_df[cat_cols])
    te_cats = enc.transform(te_df[cat_cols])

    # Compute degree centrality on training co-resistance pairs only when available;
    # fall back to network_metrics mapping if per-genome matrix is not present.
    centrality_map = dict(zip(net_df["Antibiotic"], net_df["Degree Centrality"]))
    global_rate = tr_df["label"].mean()
    interface_rates = tr_df.groupby("Interface")["label"].mean()

    def assemble(sub_df: pd.DataFrame, cats: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "org_encoded": cats[:, 0],
                "ab_encoded": cats[:, 1],
                "interface_encoded": cats[:, 2],
                "ab_centrality": sub_df["Antibiotic"].map(centrality_map).fillna(0.0).values,
                "interface_resist_rate": sub_df["Interface"].map(interface_rates).fillna(global_rate).values,
            },
            index=sub_df.index,
        )

    return assemble(tr_df, tr_cats), assemble(te_df, te_cats)

X_train, X_test = build_features(train_df, test_df, network_metrics)
y_train = train_df["label"].values
y_test = test_df["label"].values

rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
rf.fit(X_train, y_train)
rf_prob = rf.predict_proba(X_test)[:, 1]
rf_auc = roc_auc_score(y_test, rf_prob)
rf_ap = average_precision_score(y_test, rf_prob)

gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb.fit(X_train, y_train)
gb_prob = gb.predict_proba(X_test)[:, 1]
gb_auc = roc_auc_score(y_test, gb_prob)
gb_ap = average_precision_score(y_test, gb_prob)

gkf = GroupKFold(n_splits=5)
rf_cv_scores, gb_cv_scores = [], []
for fold_tr, fold_va in gkf.split(df_ml, y_all, groups=groups):
    ftr = df_ml.iloc[fold_tr]
    fva = df_ml.iloc[fold_va]
    X_ftr, X_fva = build_features(ftr, fva, network_metrics)
    rf_f = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    rf_f.fit(X_ftr, ftr["label"].values)
    rf_cv_scores.append(roc_auc_score(fva["label"].values, rf_f.predict_proba(X_fva)[:, 1]))

    gb_f = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gb_f.fit(X_ftr, ftr["label"].values)
    gb_cv_scores.append(roc_auc_score(fva["label"].values, gb_f.predict_proba(X_fva)[:, 1]))

print(f"RF holdout ROC-AUC: {rf_auc:.3f} | PR-AUC: {rf_ap:.3f} | GroupKFold ROC-AUC: {np.mean(rf_cv_scores):.3f} +/- {np.std(rf_cv_scores):.3f}")
print(f"GB holdout ROC-AUC: {gb_auc:.3f} | PR-AUC: {gb_ap:.3f} | GroupKFold ROC-AUC: {np.mean(gb_cv_scores):.3f} +/- {np.std(gb_cv_scores):.3f}")

# 1. ROC Curves
plt.figure(figsize=(8, 6))
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_prob)
fpr_gb, tpr_gb, _ = roc_curve(y_test, gb_prob)
plt.plot(fpr_rf, tpr_rf, color="#e74c3c", linewidth=2, label=f"Random Forest (AUC={rf_auc:.3f})")
plt.plot(fpr_gb, tpr_gb, color="#3498db", linewidth=2, label=f"Gradient Boosting (AUC={gb_auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random classifier")
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)
plt.title("ROC Curves — Genome-Grouped AMR Resistance Prediction", fontsize=13, fontweight="bold")
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "roc_curves.png", dpi=300, bbox_inches="tight")
plt.close()

# 2. Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, prob) in zip(axes, [("Random Forest", rf_prob), ("Gradient Boosting", gb_prob)]):
    pred = (prob > 0.5).astype(int)
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        cbar=False,
        xticklabels=["Susceptible", "Resistant"],
        yticklabels=["Susceptible", "Resistant"],
    )
    ax.set_title(f"{name} Confusion Matrix", fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

# 3. True SHAP Feature Importance (mean |SHAP| for resistant class)
sample_n = min(1000, len(X_test))
X_shap = X_test.sample(n=sample_n, random_state=42)
explainer = shap.TreeExplainer(rf)
shap_vals = explainer.shap_values(X_shap)
if isinstance(shap_vals, list):
    cls1_shap = shap_vals[1]
elif shap_vals.ndim == 3:
    cls1_shap = shap_vals[:, :, 1]
else:
    cls1_shap = shap_vals

mean_abs_shap = np.abs(cls1_shap).mean(axis=0)
importance_df = pd.DataFrame(
    {"Feature": X_train.columns, "MeanAbsSHAP": mean_abs_shap}
).sort_values("MeanAbsSHAP", ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(importance_df["Feature"], importance_df["MeanAbsSHAP"], color="#2ecc71")
plt.xlabel("Mean |SHAP value| (impact on resistant-class output)", fontsize=12)
plt.title("SHAP Feature Importance — Genome-Grouped Random Forest", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "shap_importance.png", dpi=300, bbox_inches="tight")
plt.close()

# 4. Composite Priority Score (weighted sum)
risk_df = network_metrics.copy()
ab_resist_rate = df_ml.groupby("Antibiotic")["label"].mean()
risk_df["Mean Resistance Rate"] = risk_df["Antibiotic"].map(ab_resist_rate).fillna(0.0)
risk_df["Spillover Risk Score"] = (
    risk_df["Degree Centrality"] * 0.4
    + risk_df["Betweenness Centrality"] * 0.3
    + risk_df["Mean Resistance Rate"] * 0.3
)
risk_df = risk_df.sort_values("Spillover Risk Score", ascending=False)
risk_df.to_csv(RESULTS_DIR / "spillover_risk_scores.csv", index=False)

top15 = risk_df.head(15)
plt.figure(figsize=(12, 7))
plt.barh(
    top15["Antibiotic"],
    top15["Spillover Risk Score"],
    color=plt.cm.RdYlGn_r(np.linspace(0.2, 0.9, len(top15))),
)
plt.xlabel("Composite Priority Score (0.4 Degree + 0.3 Betweenness + 0.3 Mean Rate)", fontsize=11)
plt.title("AMR Cross-Compartment Priority Score — Top 15 Antibiotics", fontsize=13, fontweight="bold")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "spillover_risk_scores.png", dpi=300, bbox_inches="tight")
plt.close()