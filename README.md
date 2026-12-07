# Supervised and Unsupervised Machine Learning — Course Project

Comprehensive machine learning coursework project covering **Multi-Class Image Classification**, **Nonlinear & Regularized Regression**, **K-Means Clustering (from scratch)**, and **Covariance-based Principal Component Analysis (from scratch)** across three benchmark datasets.

**Institution:** Indian Institute of Information Technology Sri City (IIIT Sri City)  
**Faculty Advisor:** Dr. Mrinmoy Ghorai  
**Authors:**
- **P Mohan Sai Praneeth** (`S20240010179`)
- **Tellakula Chaitanya Naga Sai Pavan** (`S20240010237`)

---

## Repository Structure

```text
ML_Course_Project/
├── README.md
├── requirements.txt
├── .gitignore
├── .gitattributes                                              # Git LFS tracking for large Fashion-MNIST files
├── notebooks/
│   ├── S20240010179_S20240010237_Classification (3).ipynb      # Q1: KNN, Decision Tree, RBF-SVM & Custom CNN (Fashion-MNIST)
│   ├── S20240010179_S20240010237_Regression (2).ipynb          # Q2: Batch GD, Polynomial, Ridge & Lasso (Vehicle CO₂)
│   ├── Up_S20240010179_S20240010237_Regression_Updated (1).ipynb # Q2 Extended: LR sweep, Degrees 1–6 & 350/350 diagnostic
│   └── S20240010179_S20240010237_KMeans_PCA (1).ipynb          # Q3: Manual NumPy K-Means & Covariance PCA (UCI Red Wine)
├── datasets/
│   ├── Fashion-MNIST_Classification/                           # Zalando Fashion-MNIST CSV & IDX ubyte files (LFS for >20 MB)
│   ├── CO2_Emissions_Regression/                               # Canada Vehicle CO₂ Emissions CSV & Data Description
│   └── UCI_wine_quality_Clustering/                            # UCI Wine Quality (red, white, metadata)
├── reports/
│   ├── S20240010179_S20240010237_ML_Assignment_Report_Final_REVISED.pdf  # Final revised 28-page project report
│   ├── 99_S20240010179_S20240010237_ML_Assignment_Report_Updated (1).pdf # Extended 36-page report (updated regression study)
│   └── Draft_S20240010179_S20240010237_ML_Assignment_Report (1).pdf      # Initial 28-page draft report
└── presentation/
    ├── Final_ML_Project_Presentation_Final_Updated.pptx        # Complete 37-slide final presentation
    └── ML_Project_Presentation_Final_Updated (2).pptx         # Compact 34-slide presentation variant
```

---

## Project Overview & Key Results

All experiments use fixed random seed `42`, training-only cross-validation for hyperparameter selection, and strict separation of held-out test partitions.

### 1. Image Classification — Fashion-MNIST
- **Notebook:** [`S20240010179_S20240010237_Classification (3).ipynb`](notebooks/S20240010179_S20240010237_Classification%20%283%29.ipynb)
- **Dataset:** 70,000 grayscale `28×28` clothing images across 10 classes (`datasets/Fashion-MNIST_Classification/`).
- **Split & Preprocessing:** Stratified 40,000 training images (4,000/class) and 10,000 official test images (1,000/class) — exact 80:20 allocation; pixel values scaled to `[0, 1]`. KNN and RBF-SVM use 100-component unwhitened PCA (~91.20% variance retained).
- **Models & Tuning:**
  - **KNN:** 5-fold stratified CV on 12,000 training subset over $K \in [5, 15]$ selected `K = 8` (mean CV macro F1 `0.832365`).
  - **Decision Tree:** 5-fold CV selected `max_depth = 12` (`min_samples_leaf = 10`, mean CV macro F1 `0.771718`, 651 leaves on full 40k refit).
  - **RBF-SVM:** `C = 1`, `gamma = scale`, calibrated probability prediction (`14,209` support vectors).
  - **Custom CNN (`FashionCNN`, 60,874 params):** Three `3×3` conv + activation + `2×2` max-pool blocks (`16 → 32 → 64` filters), `Linear(576, 64)`, `Dropout(0.4)`, `Linear(64, 10)`, trained for 20 epochs with Adam (`lr=0.001`, `weight_decay=1e-4`, batch size `64`).

| Classifier | Train Acc (%) | Test Acc (%) | Gap (pp) | Macro F1 | Macro OvR ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **KNN (`K=8`)** | 88.74 | 85.42 | 3.32 | 0.8533 | 0.9740 |
| **Decision Tree (`depth=12`)** | 86.94 | 80.24 | 6.70 | 0.8023 | 0.9582 |
| **RBF-SVM** | 90.56 | 87.83 | 2.74 | 0.8780 | 0.9898 |
| **CNN (ReLU baseline)** | **93.22** | **90.13** | 3.09 | **0.9009** | **0.9934** |

- **Exploratory 20-Epoch CNN Activation Ablation:**

| Activation | Train Acc (%) | Test Acc (%) | Macro F1 | Macro AUC | Test Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ReLU | 93.22 | 90.13 | 0.900932 | 0.993363 | 0.274465 |
| LeakyReLU (`0.01`) | 94.44 | 90.89 | 0.908515 | 0.993863 | 0.261510 |
| **ELU** | **96.09** | **91.52** | **0.915033** | **0.994266** | 0.260697 |
| GELU | 95.74 | 91.24 | 0.912218 | 0.994253 | **0.258714** |

---

### 2. Regression — Vehicle CO₂ Emissions
- **Notebooks:**
  - Primary: [`S20240010179_S20240010237_Regression (2).ipynb`](notebooks/S20240010179_S20240010237_Regression%20%282%29.ipynb)
  - Extended Analysis: [`Up_S20240010179_S20240010237_Regression_Updated (1).ipynb`](notebooks/Up_S20240010179_S20240010237_Regression_Updated%20%281%29.ipynb)
- **Dataset:** `CO2 Emissions_Canada.csv` (`datasets/CO2_Emissions_Regression/`) — 7,385 raw rows cleaned to 6,282 unique records (1,103 exact duplicates removed); 80:20 split into 5,025 training and 1,257 test records.
- **Features:** `Engine Size(L)`, `Cylinders`, `Fuel Consumption Comb (L/100 km)` (numerical, scaled), and `Fuel Type` (one-hot encoded). Target: `CO2 Emissions(g/km)`.
- **Primary Model Comparison (5-fold training CV selected degree 4 → 37 features):**

| Model | Hyperparameters | Test MSE ((g/km)²) | Test RMSE (g/km) | Pearson R | $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Linear GD (NumPy from scratch)** | $\eta = 0.01$, 10,075 iters | 45.7173 | 6.7615 | 0.9937 | 0.9873 |
| **Polynomial OLS** | Degree 4 | 26.7599 | 5.1730 | 0.9963 | 0.9926 |
| **Ridge Polynomial** | Degree 4, $\alpha = 1.0$ | **26.6999** | **5.1672** | **0.9963** | **0.9926** |
| **Lasso Polynomial** | Degree 4, $\alpha = 0.001$ | 26.8519 | 5.1819 | 0.9963 | 0.9926 |

- **Extended Study Highlights (`Regression_Updated`):** Evaluates a 7-rate GD convergence study (selecting $\eta = 0.3$ converging in 541 updates), polynomial degrees `1–6` conditioning diagnostics (demonstrating severe instability at degree 6 with CV RMSE `621.75 g/km`), independent per-degree Ridge/Lasso CV grids, and a separate `350/350` training-only diagnostic split.

---

### 3. Unsupervised Learning — K-Means Clustering & Covariance PCA (UCI Red Wine)
- **Notebook:** [`S20240010179_S20240010237_KMeans_PCA (1).ipynb`](notebooks/S20240010179_S20240010237_KMeans_PCA%20%281%29.ipynb)
- **Dataset:** `winequality-red.csv` (`datasets/UCI_wine_quality_Clustering/`) — 1,599 observations, 11 standardized physicochemical features (`quality` excluded from fitting; 240 exact duplicates retained).

#### Manual NumPy K-Means (`KMeansScratch`)
Lloyd's algorithm with 5 random restarts (`seed=42`), squared Euclidean distance assignment, and empty-cluster repair across $K \in \{2, 3, 4, 5, 6\}$:

| $K$ | WCSS (standardized units) | Winning Iterations | Cluster Sizes |
| :---: | :---: | :---: | :--- |
| 2 | 14,330.1198 | 10 | `590, 1009` |
| **3 (selected)** | **12,629.9746** | **12** | **`375, 722, 502`** |
| 4 | 11,459.1490 | 14 | `553, 311, 335, 400` |
| 5 | 10,155.5096 | 17 | `370, 311, 553, 337, 28` |
| 6 | 9,361.9618 | 22 | `529, 34, 303, 362, 29, 342` |

#### Manual Covariance PCA (`PCAFromScratch`)
Computed via sample covariance matrix $C = \frac{1}{n-1} X_c^T X_c$ and symmetric eigendecomposition (`np.linalg.eigh`), total trace `11.006884`:
- **PC1:** `28.1739%` variance (eigenvalue `3.1011`) — fixed acidity / citric acid / density vs. pH
- **PC2:** `17.5083%` variance (eigenvalue `1.9271`) — total & free sulfur dioxide vs. alcohol
- **PC3:** `14.0958%` variance (eigenvalue `1.5515`) — alcohol vs. volatile acidity
- **Cumulative Variance Retained:** 2 PCs = **45.6822%**, 3 PCs = **59.7781%**, 7 PCs = **90.8319%**

---

## Setup & Usage

### Prerequisites
- Python `>=3.10` (tested on `3.13`)
- [Git LFS](https://git-lfs.com/) (required to pull the large Fashion-MNIST files in `datasets/Fashion-MNIST_Classification/`)

### Clone & Install

```bash
git lfs install
git clone https://github.com/me-coder7/ML_Course_Project.git
cd ML_Course_Project

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### Running the Notebooks
1. Launch Jupyter (`jupyter notebook` or `jupyter lab`) or open any `.ipynb` file in `notebooks/` in VS Code / Google Colab.
2. **Dataset Loading Notes:**
   - **Classification:** Downloads Fashion-MNIST automatically via `torchvision.datasets.FashionMNIST` (with `tensorflow.keras.datasets.fashion_mnist` fallback). Local IDX/CSV copies are stored in `datasets/Fashion-MNIST_Classification/`.
   - **Regression:** Automatically fetches via `kagglehub` (`debajyotipodder/co2-emission-by-vehicles`), or point `LOCAL_DATA_CSV` in the updated notebook to `datasets/CO2_Emissions_Regression/CO2 Emissions_Canada.csv`.
   - **K-Means & PCA:** Downloads `winequality-red.csv` from the UCI repository automatically, with local reference data in `datasets/UCI_wine_quality_Clustering/`.

---

## Reports & Presentations
- **Final Report:** [`reports/S20240010179_S20240010237_ML_Assignment_Report_Final_REVISED.pdf`](reports/S20240010179_S20240010237_ML_Assignment_Report_Final_REVISED.pdf)
- **Extended Report:** [`reports/99_S20240010179_S20240010237_ML_Assignment_Report_Updated (1).pdf`](reports/99_S20240010179_S20240010237_ML_Assignment_Report_Updated%20%281%29.pdf)
- **Draft Report:** [`reports/Draft_S20240010179_S20240010237_ML_Assignment_Report (1).pdf`](reports/Draft_S20240010179_S20240010237_ML_Assignment_Report%20%281%29.pdf)
- **Final Presentation (37 slides):** [`presentation/Final_ML_Project_Presentation_Final_Updated.pptx`](presentation/Final_ML_Project_Presentation_Final_Updated.pptx)
- **Compact Presentation (34 slides):** [`presentation/ML_Project_Presentation_Final_Updated (2).pptx`](presentation/ML_Project_Presentation_Final_Updated%20%282%29.pptx)

---

## References
1. Zalando Research — [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
2. Debajyoti Podder — [CO2 Emission by Vehicles (Kaggle)](https://www.kaggle.com/datasets/debajyotipodder/co2-emission-by-vehicles)
3. P. Cortez, A. Cerdeira, F. Almeida, T. Matos, and J. Reis — *Wine Quality*, UCI Machine Learning Repository, 2009 (`doi:10.24432/C56S3T`)
