from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
from Bio import Phylo
from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor
from sklearn.metrics.pairwise import euclidean_distances

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RESULTS_DIR / "combined_amr_data.csv")
print(f"Loaded: {df.shape}")

# Build per-organism phenotypic resistance rate matrix
df["Is Resistant"] = df["Resistant Phenotype"].isin(
    ["Resistant", "Nonsusceptible"]
).astype(int)

org_ab_matrix = (
    df.groupby(["Organism", "Antibiotic"])["Is Resistant"]
    .mean()
    .unstack(fill_value=0.0)
)

organisms = list(org_ab_matrix.index)
dist_matrix = euclidean_distances(org_ab_matrix.values)
dist_df = pd.DataFrame(dist_matrix, index=organisms, columns=organisms)
dist_df.to_csv(RESULTS_DIR / "resistance_distances.csv")

# Neighbor-Joining dendrogram on phenotypic resistance profiles (not DNA alignment)
n = len(organisms)
lower_triangle = [
    [float(dist_matrix[i][j]) for j in range(i + 1)]
    for i in range(n)
]
dm = DistanceMatrix(organisms, lower_triangle)
tree = DistanceTreeConstructor().nj(dm)

interface_map = {
    "E.coli": "Human",
    "S.enterica": "Human",
    "S.aureus": "Animal",
    "A.baumannii": "Environment",
    "P.aeruginosa": "Environment",
}
interface_colors = {
    "Human": "#e74c3c",
    "Animal": "#f39c12",
    "Environment": "#27ae60",
}

# 1. Resistance-Profile Dendrogram
fig, ax = plt.subplots(figsize=(12, 8))
Phylo.draw(
    tree,
    axes=ax,
    do_show=False,
    label_func=lambda x: x.name if x.name else "",
)
for text in ax.texts:
    label = text.get_text().strip()
    if label in interface_map:
        text.set_color(interface_colors[interface_map[label]])
        text.set_fontsize(12)
        text.set_fontweight("bold")

ax.set_title(
    "Phenotypic Resistance-Profile Dendrogram (Neighbor-Joining)\n"
    "Euclidean Distance Across Antibiotic Resistance Rates",
    fontsize=13,
    fontweight="bold",
)
legend_elements = [
    mpatches.Patch(color="#e74c3c", label="Human (E.coli, S.enterica)"),
    mpatches.Patch(color="#f39c12", label="Animal (S.aureus)"),
    mpatches.Patch(color="#27ae60", label="Environment (A.baumannii, P.aeruginosa)"),
]
ax.legend(handles=legend_elements, loc="upper right", fontsize=10)
ax.set_xlabel("Branch Length (Euclidean Resistance-Rate Distance)", fontsize=11)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "resistance_dendrogram.png", dpi=300, bbox_inches="tight")
plt.close()

# 2. Top 20 Most Variable Antibiotics Heatmap
top_ab = org_ab_matrix.var().sort_values(ascending=False).head(20).index
matrix_top = org_ab_matrix[top_ab]

fig, ax = plt.subplots(figsize=(16, 6))
im = ax.imshow(matrix_top.values, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=1)
ax.set_xticks(range(len(top_ab)))
ax.set_xticklabels(top_ab, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(len(organisms)))

yticklabels = ax.set_yticklabels(organisms, fontsize=11)
for label in yticklabels:
    org = label.get_text()
    if org in interface_map:
        label.set_color(interface_colors[interface_map[org]])
        label.set_fontweight("bold")

plt.colorbar(im, ax=ax, label="Resistance Rate (0=Susceptible, 1=Resistant)")
ax.set_title(
    "AMR Resistance Profile Comparison Across Organisms\n"
    "Top 20 Most Variable Antibiotics",
    fontsize=13,
    fontweight="bold",
)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "organism_amr_profiles.png", dpi=300, bbox_inches="tight")
plt.close()

# 3. Pairwise Phenotypic Resistance Distance Matrix
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(dist_matrix, cmap="Blues", aspect="auto")
ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(organisms, rotation=45, ha="right", fontsize=10)
ax.set_yticklabels(organisms, fontsize=10)

for label in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
    org = label.get_text()
    if org in interface_map:
        label.set_color(interface_colors[interface_map[org]])
        label.set_fontweight("bold")

for i in range(n):
    for j in range(n):
        ax.text(j, i, f"{dist_matrix[i, j]:.2f}", ha="center", va="center", fontsize=9, color="black")

plt.colorbar(im, ax=ax, label="Euclidean Resistance-Profile Distance")
ax.set_title(
    "Pairwise Phenotypic Resistance Distance Matrix\n"
    "Red=Human | Orange=Animal | Green=Environment",
    fontsize=12,
    fontweight="bold",
)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "resistance_distance_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

print("Updated phenotypic resistance dendrogram and distance outputs:")
print(dist_df.round(3))