# Artificial Intelligence for Security Measures Against Malicious Links

This repository accompanies the Brac University capstone project **“Artificial Intelligence for Security Measures Against Malicious Links.”** It combines tabular URL features, boosting-based machine learning models, and interpretability tooling to detect malicious web, social, QR, and custom links in real time.

## Repository Layout

- `Code Files/trainTest.ipynb` – end-to-end training pipeline: dataset curation, balancing, feature engineering, model training, and interpretability.
- `Code Files/testingOnly.ipynb` – reproducible evaluation of stored models on two external test sets (balanced vs. imbalanced).
- `Code Files/Saved models/` – pretrained pickles (`*_static_model.pkl`) for AdaBoost, CatBoost, Gradient Boosting, HistGradientBoosting, NGBoost, Stacked ensemble, and XGBoost.
- `Datasets/` – raw Kaggle inputs (`kaggle-Train ds*.csv`, `kaggle-Test ds*.csv`) plus engineered exports (`after feature engineering *.csv`).
- `dSpace Format.pdf` – full written report used in preparing this README.

> **Note:** The notebooks expect certain CSV names (e.g., `DS-1.csv`, `DS-2.csv`). Either rename the provided Kaggle files or update the notebook paths before running.

## Data Pipeline

1. **Malicious corpus** – merges three Kaggle sources, normalizes column names, forces the `label` to `malicious`, classifies each URL into classes (`0=web`, `1=social`, `2=QR`, `3=custom`), and samples 25k links balanced across subclasses.
2. **Benign corpus** – similar process for benign samples, using the same class mapping and sampling strategy to reach 25k rows.
3. **Training set** – concatenates benign and malicious subsets into a 50k-row balanced dataset stored as `s.csv`.
4. **Feature engineering** – derives 12 handcrafted URL features persisted in `s_features.csv`:
   - `url_length`, `num_digits`, `num_special_chars`, `has_https`, `num_subdomains`, `has_ip`, `num_params`, `num_slashes`, `num_hyphens`, `is_short_url`, `is_long_url`, `has_suspicious_keyword`.
5. **External test sets** – two Kaggle datasets (`DS-6`, `DS-7`) are cleaned and feature engineered into `test_dataset1.csv` (balanced) and `test_dataset2.csv` (imbalanced) for generalization studies.

## Model Training & Interpretability

The training notebook benchmarks the following tree-based boosting models with an 80/20 stratified split:

- XGBoost
- Gradient Boosting (sklearn)
- CatBoost
- AdaBoost
- HistGradientBoosting (referred to as "High Gradient Boosting" in the report)
- NGBoost
- A stacked ensemble with HistGradientBoosting as the base learner and CatBoost as the meta learner (`passthrough=True`).

Each run logs training time and core metrics (accuracy, precision, recall, F1, ROC-AUC, PR-AUC). LIME explanations highlight how features such as `has_https`, `has_suspicious_keyword`, and `num_slashes` drive predictions. Models are persisted via `joblib.dump` for reuse.

## Evaluation Summary (from Report)

All numbers originate from `dSpace Format.pdf`, Section 4.

### Balanced Test Set (`test_dataset1.csv`)

| Model | Time (s) | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.018 | 0.912 | 0.889 | 0.947 | 0.917 | 0.921 | 0.799 |
| Gradient Boosting | 0.032 | 0.916 | 0.894 | 0.951 | 0.922 | 0.924 | 0.801 |
| CatBoost | 0.045 | 0.914 | 0.896 | 0.948 | 0.921 | 0.922 | 0.800 |
| AdaBoost | 0.025 | 0.904 | 0.882 | 0.933 | 0.906 | 0.903 | 0.880 |
| HistGradientBoosting | 0.038 | 0.920 | 0.902 | 0.956 | 0.928 | 0.927 | 0.895 |
| NGBoost | 0.065 | 0.913 | 0.891 | 0.949 | 0.919 | 0.920 | 0.889 |
| Stacked (CatBoost + HistGB) | 0.060 | 0.919 | 0.901 | 0.954 | 0.927 | 0.926 | 0.906 |

### Imbalanced Test Set (`test_dataset2.csv`)

| Model | Time (s) | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.019 | 0.860 | 0.815 | 0.943 | 0.874 | 0.872 | 0.817 |
| Gradient Boosting | 0.031 | 0.865 | 0.820 | 0.947 | 0.879 | 0.875 | 0.801 |
| CatBoost | 0.044 | 0.863 | 0.821 | 0.945 | 0.878 | 0.874 | 0.824 |
| AdaBoost | 0.026 | 0.853 | 0.811 | 0.936 | 0.869 | 0.862 | 0.827 |
| HistGradientBoosting | 0.036 | 0.868 | 0.825 | 0.952 | 0.884 | 0.878 | 0.804 |
| NGBoost | 0.067 | 0.861 | 0.818 | 0.944 | 0.877 | 0.870 | 0.746 |
| Stacked (CatBoost + HistGB) | 0.062 | 0.867 | 0.823 | 0.949 | 0.882 | 0.877 | 0.853 |

**Key findings**

- HistGradientBoosting achieved the strongest recall and F1 across both datasets, making it the preferred standalone model for high-risk security use.
- The stacked CatBoost + HistGradientBoosting ensemble nearly matched the best scores while improving PR-AUC on the imbalanced set (0.853), signalling stronger resilience when positive/negative ratios drift.
- AdaBoost trained quickly but lagged in discrimination metrics, so it serves mainly as a lightweight baseline.

## Reproducing the Experiments

1. **Environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install pandas scikit-learn xgboost catboost lightgbm ngboost lime shap seaborn matplotlib joblib
   ```
2. **Prepare data**
   - Ensure the Kaggle CSVs from `Datasets/` are renamed or symlinked to the filenames the notebooks expect (`DS-1.csv`, `DS-2.csv`, `DS-3.csv`, etc.).
   - Place working copies alongside the notebooks (`Code Files/`).
3. **Training**
   - Open `Code Files/trainTest.ipynb` in Jupyter.
   - Execute sequentially to regenerate `links.csv`, `benign_links.csv`, `s.csv`, `s_features.csv`, visualizations, trained models (e.g., `ngboost_model.pkl`, `stacked_model.pkl`).
4. **Testing**
   - Run `Code Files/testingOnly.ipynb` to rebuild `test_dataset{1,2}.csv` and score the available `Saved models/*.pkl`.
   - Update any loader paths if you prefer to use the freshly exported models (without the `_static` suffix).

## Saved Model Artifacts

Pretrained pickles live in `Code Files/Saved models/`:

- `adaboost_static_model.pkl`
- `catboost_static_model.pkl`
- `gradientboosting_static_model.pkl`
- `histgradientboosting_static_model.pkl`
- `ngboost_static_model.pkl`
- `stacked_static_model.pkl`
- `xgboost_static_model.pkl`

You can load them directly (e.g., `joblib.load('Code Files/Saved models/stacked_static_model.pkl')`) and reuse the feature list shown above.

## Report Highlights

The accompanying PDF provides deeper context:

- **Contributions:** curates a balanced 50k-link training set across four malicious link categories, benchmarks seven boosting models, and demonstrates interpretable defenses using LIME.
- **Limitations:** focuses solely on boosting algorithms, relies on publicly available Kaggle datasets, and omits content-level or contextual features due to compute constraints.
- **Future work:** extend to deep learning architectures (CNN/RNN/Transformers), incorporate real-time deployment, broaden datasets with enterprise telemetry, add content/network features, and enhance explainability tooling.

## Acknowledgements

Project by Tajbiha Mehonaj Rinvee, Nowshin Sayara, and Ziana Jesin Bhuiyan under the supervision of Annajiat Alim Rasel (Brac University, CSE Department). See `dSpace Format.pdf` for the full academic submission.
