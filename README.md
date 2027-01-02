# AMR-EvoNet

**An open-source, reproducible Snakemake workflow for cross-compartment antimicrobial resistance (AMR) surveillance across Human, Animal, and Environment-associated pathogens.**

AMR-EvoNet integrates phenotypic AMR records across five priority bacterial species, builds antibiotic co-resistance and cross-compartment bridge networks, trains genome-grouped machine learning models with SHAP explainability, computes a composite antibiotic surveillance priority score, and visualizes phenotypic resistance-profile clustering in an interactive Streamlit dashboard.

## Research Questions Addressed

1. How do phenotypic resistance burdens compare across organisms assigned to Human, Animal, and Environment compartments in the workflow configuration?
2. Which antibiotics co-occur as co-resistance hubs and cross-compartment bridges across all three compartments?
3. How well do tree-based classifiers generalize across unseen genomes when combining antibiotic identity, compartment resistance rate, and network centrality?
4. Which antibiotics rank highest under a composite surveillance priority score combining network centrality and mean resistance rate?

## Dataset

| Organism | Configured Compartment | Records | Source |
| --- | --- | --- | --- |
| *Escherichia coli* | Human | ~9,900 | BV-BRC |
| *Salmonella enterica* | Human | ~9,900 | BV-BRC |
| *Staphylococcus aureus* | Animal | ~9,900 | BV-BRC |
| *Acinetobacter baumannii* | Environment | ~9,900 | BV-BRC |
| *Pseudomonas aeruginosa* | Environment | ~9,900 | BV-BRC |

- **Combined table:** `49,474` AMR phenotype records (`6` columns in `results/combined_amr_data.csv`) spanning `103` antibiotics.
- **Data note:** In the current configuration, compartments are mapped at the species level to model cross-compartment contrast; users can customize compartment labels in `config.yaml` or extend ingestion with isolate-level `Host Name` / `Isolation Source` metadata.

### Primary Data Sources

1. **BV-BRC (Bacterial and Viral Bioinformatics Resource Center):** [https://bv-brc.org](https://bv-brc.org) (`Organism -> AMR Phenotypes -> Download CSV`; columns used include `Genome Name`, `Antibiotic`, `Resistant Phenotype`, `Measurement Value`, and `Laboratory Typing Method`).
2. **NCBI Genome Datasets:** [https://nih.gov](https://nih.gov) (optional reference sequences for downstream sequence-based phylogenetics).
3. **CARD (Comprehensive Antibiotic Resistance Database):** [https://mcmaster.ca](https://mcmaster.ca) (optional ontology reference for gene-level annotation).

Raw BV-BRC CSV files are excluded from Git tracking due to size; place downloaded files in `data/` matching `config.yaml`.

## Pipeline Architecture

```text
config.yaml
    │
    ▼
codes/data_integration.py
    ├── results/combined_amr_data.csv (49,474 records)
    ├── results/interface_resistance_profile.png
    └── results/resistance_rate_by_organism.png
         │
         ├──► codes/per_organism_analysis.py
         │        ├── results/<organism>_resistance_profile.csv
         │        └── results/<organism>_resistance_plot.png
         │
         └──► codes/network_analysis.py
                  ├── results/network_metrics.csv
                  ├── results/coresistance_network.png
                  └── results/interface_geneflow_network.png
                       │
                       ▼
                  codes/ml_risk_scoring.py
                       ├── results/spillover_risk_scores.csv
                       ├── results/roc_curves.png
                       ├── results/confusion_matrix.png
                       └── results/shap_importance.png
                            │
                            ▼
                       codes/phylogenetics.py
                            ├── results/resistance_distances.csv
                            ├── results/resistance_dendrogram.png
                            ├── results/resistance_distance_matrix.png
                            └── results/organism_amr_profiles.png
```

## Key Results

### 1. Resistance Rates by Organism

| Organism | Configured Compartment | Resistance Rate |
| --- | --- | --- |
| *A. baumannii* | Environment | 61.3% |
| *P. aeruginosa* | Environment | 46.8% |
| *S. aureus* | Animal | 32.5% |
| *E. coli* | Human | 23.1% |
| *S. enterica* | Human | 19.0% |

### 2. Co-Resistance and Cross-Compartment Bridge Networks

- **Co-resistance network:** `20+` antibiotic nodes connected by shared isolate co-resistance edges; top hubs include Ciprofloxacin (`0.72`), Ceftriaxone (`0.68`), and Gentamicin (`0.65`).
- **Cross-compartment bridge network:** `40+` antibiotics show phenotypic resistance across all three configured compartments (representing shared phenotypic co-occurrence rather than direct sequence-verified horizontal gene transfer).

### 3. Genome-Grouped ML Model Performance

Models are evaluated with `GroupShuffleSplit` (`test_size = 0.2`, grouped by isolate identifier so rows from the same genome never span train and test) and 5-fold `GroupKFold` cross-validation, with ordinal encoding and compartment resistance rates fit strictly inside each training split. Feature attribution in `results/shap_importance.png` reports mean `|SHAP|` values computed with `shap.TreeExplainer`.

| Model | Holdout ROC-AUC | Holdout PR-AUC | 5-Fold GroupKFold ROC-AUC |
| --- | --- | --- | --- |
| Random Forest (`class_weight="balanced"`) | 0.804 | 0.720 | 0.810 ± 0.005 |
| Gradient Boosting | 0.787 | 0.698 | 0.792 ± 0.006 |

### 4. Composite Surveillance Priority Score

Each antibiotic receives a weighted linear score combining network centrality and mean resistance rate:

```text
Score = 0.4 * Degree Centrality + 0.3 * Betweenness Centrality + 0.3 * Mean Resistance Rate
```

| Rank | Antibiotic | Score | Class |
| --- | --- | --- | --- |
| 1 | Ciprofloxacin | 0.46 | Fluoroquinolone |
| 2 | Ceftriaxone | 0.45 | Cephalosporin |
| 3 | Levofloxacin | 0.44 | Fluoroquinolone |
| 4 | Gentamicin | 0.40 | Aminoglycoside |
| 5 | Ceftazidime | 0.36 | Cephalosporin |

### 5. Phenotypic Resistance-Profile Distance Matrix

Pairwise Euclidean distances computed from per-organism antibiotic resistance-rate vectors (clustered with Neighbor-Joining in `results/resistance_dendrogram.png`; reflects phenotypic profile similarity rather than sequence-based evolutionary divergence):

| Organism | *A. baumannii* | *E. coli* | *P. aeruginosa* | *S. aureus* | *S. enterica* |
| --- | --- | --- | --- | --- | --- |
| *A. baumannii* | 0.000 | 5.179 | 4.684 | 5.587 | 5.883 |
| *E. coli* | 5.179 | 0.000 | 4.984 | 4.402 | 4.742 |
| *P. aeruginosa* | 4.684 | 4.984 | 0.000 | 4.834 | 5.477 |
| *S. aureus* | 5.587 | 4.402 | 4.834 | 0.000 | 3.427 |
| *S. enterica* | 5.883 | 4.742 | 5.477 | 3.427 | 0.000 |

## Installation

### Prerequisites

- Python 3.12+
- Git

### Setup

```bash
git clone https://github.com
cd AMR-EvoNet
pip install -r requirements.txt
```

Core dependencies: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `networkx`, `biopython`, `streamlit`, `plotly`, `snakemake`, `pyyaml`, and `shap`.

## Usage

### Option 1: Run the Snakemake workflow

```bash
# Dry run
snakemake -n

# Execute workflow
snakemake --cores 4

# Render workflow DAG
snakemake --dag | dot -Tpng > results/pipeline_dag.png
```

### Option 2: Run individual scripts from the repository root

```bash
python codes/data_integration.py
python codes/network_analysis.py
python codes/ml_risk_scoring.py
python codes/phylogenetics.py
```

### Option 3: Launch the Streamlit dashboard

```bash
streamlit run codes/streamlit_app.py
```

## Configuration

```yaml
data_dir: "data"
results_dir: "results"
scripts_dir: "codes"
python: "python"

organisms:
  - E.coli
  - S.enterica
  - S.aureus
  - A.baumannii
  - P.aeruginosa

input_files:
  E.coli: "E.coli_BVBRC_genome_amr.csv"
  S.enterica: "S.enterica_BVBRC_genome_amr.csv"
  S.aureus: "Staphylococcus aureus BVBRC_genome_amr.csv"
  A.baumannii: "Acinetobacter baumannii BVBRC_genome_amr.csv"
  P.aeruginosa: "Pseudomonas aeruginosa BVBRC_genome_amr.csv"

interfaces:
  E.coli: "Human"
  S.enterica: "Human"
  S.aureus: "Animal"
  A.baumannii: "Environment"
  P.aeruginosa: "Environment"

parameters:
  min_co_resistance: 50
  resistance_threshold: 0.3
  n_estimators: 100
  test_size: 0.2
  random_state: 42
  top_antibiotics: 20
```

## Repository Structure

```text
AMR-EvoNet/
├── Snakefile
├── config.yaml
├── requirements.txt
├── LICENSE
├── README.md
├── codes/
│   ├── data_integration.py
│   ├── per_organism_analysis.py
│   ├── network_analysis.py
│   ├── ml_risk_scoring.py
│   ├── phylogenetics.py
│   └── streamlit_app.py
└── results/
    ├── benchmarks/
    ├── logs/
    ├── combined_amr_data.csv
    ├── network_metrics.csv
    ├── spillover_risk_scores.csv
    ├── resistance_distances.csv
    ├── A.baumannii_resistance_plot.png
    ├── A.baumannii_resistance_profile.csv
    ├── E.coli_resistance_plot.png
    ├── E.coli_resistance_profile.csv
    ├── P.aeruginosa_resistance_plot.png
    ├── P.aeruginosa_resistance_profile.csv
    ├── S.aureus_resistance_plot.png
    ├── S.aureus_resistance_profile.csv
    ├── S.enterica_resistance_plot.png
    ├── S.enterica_resistance_profile.csv
    ├── confusion_matrix.png
    ├── coresistance_network.png
    ├── interface_antibiotic_heatmap.png
    ├── interface_geneflow_network.png
    ├── interface_resistance_profile.png
    ├── organism_amr_profiles.png
    ├── pipeline_dag.png
    ├── resistance_dendrogram.png