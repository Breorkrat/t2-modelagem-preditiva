"""
Script standalone para rodar APENAS as novas células de comparação
SMOTENC vs class_weight, sem re-treinar os modelos SMOTENC já salvos.

Versão: Opção A — GradientBoostingClassifier com sample_weight='balanced'
calculado internamente via GBMWithSampleWeight (sem HistGBM).
Comparação limpa: mesmo algoritmo, mesmo espaço de busca, só muda o balanceamento.

Tempo estimado: 25–30 min (otimização Optuna + treino final class_weight).
"""
import sys, json, warnings, time

# Adiciona site-packages do usuário (deve vir antes de numpy/sklearn/etc.)
sys.path.insert(0, r'C:\Users\I756455\AppData\Local\Packages\PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0\LocalCache\local-packages\Python313\site-packages')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (roc_auc_score, f1_score, precision_score, recall_score,
                              roc_curve, precision_recall_curve, average_precision_score,
                              confusion_matrix)
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
import optuna
import joblib

optuna.logging.set_verbosity(optuna.logging.WARNING)


class GBMWithSampleWeight(GradientBoostingClassifier):
    """GBM com sample_weight='balanced' calculado internamente no fit().
    Equivalente funcional a class_weight='balanced' para GradientBoostingClassifier,
    que não suporta esse parâmetro nativamente.
    """
    def fit(self, X, y, sample_weight=None, **kwargs):
        sw = compute_sample_weight('balanced', y)
        return super().fit(X, y, sample_weight=sw, **kwargs)


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

BASE       = Path(r'C:\Users\I756455\Documents\Documentos pessoais\Machine Learning\t2-modelagem-preditiva')
OUTPUT_DIR = BASE / 't2_outputs'

t0_total = time.time()

# =============================================================================
# 1. CARREGAMENTO DOS DADOS (mesma lógica da célula 0)
# =============================================================================
print(">>> Carregando dataset UCI ID 468...")
from ucimlrepo import fetch_ucirepo
dataset = fetch_ucirepo(id=468)
X_raw = dataset.data.features.copy()
y_raw = dataset.data.targets.squeeze().astype(int)

CODED_CAT_COLS = ['OperatingSystems', 'Browser', 'Region', 'TrafficType']
X_raw[CODED_CAT_COLS] = X_raw[CODED_CAT_COLS].astype(str)
X_raw['Weekend'] = X_raw['Weekend'].astype(str)

CAT_FEATURES = ['Month', 'VisitorType', 'Weekend'] + CODED_CAT_COLS
NUM_FEATURES  = [c for c in X_raw.columns if c not in CAT_FEATURES]
X = X_raw[NUM_FEATURES + CAT_FEATURES].copy()
y = y_raw.copy()

# Reconstrói o split original pelo mesmo seed (reprodutível)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y)
print(f"Treino: {X_train.shape[0]} | Teste: {X_test.shape[0]}")

# =============================================================================
# 2. FUNÇÕES (células 1, 2, 5)
# =============================================================================
def to_float(x):
    return np.asarray(x, dtype=np.float64)

def build_pipeline(classifier, use_smote=True, num_features=None, cat_features=None):
    num_features = num_features if num_features is not None else NUM_FEATURES
    cat_features = cat_features if cat_features is not None else CAT_FEATURES
    cat_idx = list(range(len(num_features), len(num_features) + len(cat_features)))
    scaler = ColumnTransformer([
        ('num', StandardScaler(), num_features),
        ('cat', 'passthrough', cat_features),
    ])
    onehot = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_idx),
    ], remainder='passthrough')
    steps = [('scaler', scaler)]
    if use_smote:
        steps.append(('smotenc', SMOTENC(categorical_features=cat_idx, random_state=RANDOM_SEED)))
    steps.extend([('onehot', onehot), ('float', FunctionTransformer(to_float)), ('model', classifier)])
    return ImbPipeline(steps=steps)

cv_internal = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

def optimize_model(model_name, n_trials=50, use_smote=True):
    label = model_name + ("" if use_smote else " (CW)")
    print(f"\n=== Otimização: {label} ({n_trials} trials) ===")
    t0 = time.time()

    def objective(trial):
        if model_name == "Gradient Boosting" and not use_smote:
            params = {
                'n_estimators':      trial.suggest_int('n_estimators', 40, 250, step=10),
                'learning_rate':     trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                'max_depth':         trial.suggest_int('max_depth', 3, 10),
                'min_samples_split': trial.suggest_int('min_samples_split', 4, 30),
                'min_samples_leaf':  trial.suggest_int('min_samples_leaf', 2, 20),
                'subsample':         trial.suggest_float('subsample', 0.6, 1.0),
            }
            clf = GBMWithSampleWeight(**params, random_state=RANDOM_SEED)
        elif model_name == "Gradient Boosting":
            params = {
                'n_estimators':      trial.suggest_int('n_estimators', 40, 250, step=10),
                'learning_rate':     trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                'max_depth':         trial.suggest_int('max_depth', 3, 10),
                'min_samples_split': trial.suggest_int('min_samples_split', 4, 30),
                'min_samples_leaf':  trial.suggest_int('min_samples_leaf', 2, 20),
                'subsample':         trial.suggest_float('subsample', 0.6, 1.0),
            }
            clf = GradientBoostingClassifier(**params, random_state=RANDOM_SEED)
        elif model_name == "Random Forest":
            params = {
                'n_estimators':      trial.suggest_int('n_estimators', 100, 300, step=50),
                'max_depth':         trial.suggest_int('max_depth', 4, 16),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 25),
                'min_samples_leaf':  trial.suggest_int('min_samples_leaf', 1, 15),
                'max_features':      trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
            }
            cw = 'balanced' if not use_smote else None
            clf = RandomForestClassifier(**params, class_weight=cw,
                                         random_state=RANDOM_SEED, n_jobs=1)
        else:
            params = {
                'C':       trial.suggest_float('C', 1e-5, 10.0, log=True),
                'penalty': trial.suggest_categorical('penalty', ['l1', 'l2']),
            }
            cw = 'balanced' if not use_smote else None
            solver = 'saga' if params['penalty'] == 'l1' else 'lbfgs'
            clf = LogisticRegression(**params, class_weight=cw, solver=solver,
                                     max_iter=1000, random_state=RANDOM_SEED)
        pipe = build_pipeline(clf, use_smote=use_smote)
        return cross_val_score(pipe, X_train, y_train, cv=cv_internal,
                               scoring='roc_auc', n_jobs=4).mean()

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials)
    elapsed = (time.time() - t0) / 60
    print(f">>> Melhor ROC-AUC: {study.best_value:.4f} | Tempo: {elapsed:.1f} min")
    print(f">>> Hiperparâmetros: {study.best_params}")
    return study

def make_clf(name, p, use_smote=True):
    if name == "Gradient Boosting":
        if use_smote:
            return GradientBoostingClassifier(**p, random_state=RANDOM_SEED)
        else:
            return GBMWithSampleWeight(**p, random_state=RANDOM_SEED)
    if name == "Random Forest":
        cw = None if use_smote else 'balanced'
        return RandomForestClassifier(**p, class_weight=cw, random_state=RANDOM_SEED, n_jobs=1)
    cw = None if use_smote else 'balanced'
    solver = 'saga' if p['penalty'] == 'l1' else 'lbfgs'
    return LogisticRegression(**p, class_weight=cw, solver=solver,
                               max_iter=1000, random_state=RANDOM_SEED)

def best_f1_threshold(y_true, proba):
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    return thr[np.argmax(f1)]

def bootstrap_ci(y_true, proba, thr, metric, n_boot=1000, seed=RANDOM_SEED):
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        if y_true[idx].min() == y_true[idx].max():
            continue
        pred = (proba[idx] >= thr).astype(int)
        vals.append(metric(y_true[idx],
                           proba[idx] if metric in (roc_auc_score, average_precision_score) else pred))
    return np.percentile(vals, [2.5, 97.5])

# =============================================================================
# 3. CARREGA RESULTADOS SMOTENC EXISTENTES (sem re-treinar)
# =============================================================================
print("\n>>> Carregando hiperparâmetros e resultados SMOTENC salvos...")
with open(OUTPUT_DIR / "best_hyperparameters.json") as f:
    best_hyperparams = json.load(f)
with open(OUTPUT_DIR / "best_cv_scores.json") as f:
    best_cv_scores = json.load(f)

results_df = pd.read_csv(OUTPUT_DIR / "test_results.csv")
print("Hiperparâmetros SMOTENC carregados.")
print(results_df[['Modelo', 'ROC-AUC', 'PR-AUC', 'F1']].to_string(index=False))

# =============================================================================
# CÉLULA A — otimização class_weight
# =============================================================================
print("\n" + "="*70)
print("CÉLULA A: Otimização Optuna — variante class_weight")
print("="*70)

_cw_path = OUTPUT_DIR / "best_hyperparameters_cw.json"

if _cw_path.exists():
    print(">>> Arquivos CW salvos encontrados — carregando (sem re-otimizar).")
    with open(_cw_path) as f:
        best_hyperparams_cw = json.load(f)
    with open(OUTPUT_DIR / "best_cv_scores_cw.json") as f:
        best_cv_scores_cw = json.load(f)
else:
    best_hyperparams_cw, best_cv_scores_cw = {}, {}
    for name in ["Gradient Boosting", "Random Forest", "Logistic Regression"]:
        study = optimize_model(name, n_trials=50, use_smote=False)
        best_hyperparams_cw[name] = study.best_params
        best_cv_scores_cw[name]   = study.best_value
        study.trials_dataframe().to_csv(
            OUTPUT_DIR / f"optuna_trials_cw_{name.replace(' ', '_')}.csv", index=False)
    with open(_cw_path, "w") as f:
        json.dump(best_hyperparams_cw, f, indent=4)
    with open(OUTPUT_DIR / "best_cv_scores_cw.json", "w") as f:
        json.dump(best_cv_scores_cw, f, indent=4)

print("\nROC-AUC CV (class_weight):", {k: round(v, 4) for k, v in best_cv_scores_cw.items()})
print("ROC-AUC CV (SMOTENC):     ", {k: round(v, 4) for k, v in best_cv_scores.items()})

# =============================================================================
# CÉLULA B — treino final + teste class_weight
# =============================================================================
print("\n" + "="*70)
print("CÉLULA B: Treino final e avaliação no teste — class_weight")
print("="*70)

final_models_cw, test_probs_cw, thresholds_cw, rows_cw = {}, {}, {}, []

for name, p in best_hyperparams_cw.items():
    print(f"\n  Treinando {name} (CW)...")
    t0 = time.time()
    pipe = build_pipeline(make_clf(name, p, use_smote=False), use_smote=False)

    oof = cross_val_predict(pipe, X_train, y_train, cv=cv_internal,
                            method='predict_proba', n_jobs=4)[:, 1]
    thr = best_f1_threshold(y_train, oof)

    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred  = (proba >= thr).astype(int)

    final_models_cw[name]  = pipe
    test_probs_cw[name]    = proba
    thresholds_cw[name]    = thr
    joblib.dump(pipe, OUTPUT_DIR / "models" / f"{name.replace(' ', '_')}_cw.joblib")

    row = {'Modelo': name, 'Estratégia': 'class_weight', 'Limiar': round(thr, 3)}
    for label, fn, use_proba in [('ROC-AUC', roc_auc_score, True),
                                 ('PR-AUC', average_precision_score, True),
                                 ('F1', f1_score, False),
                                 ('Precision', precision_score, False),
                                 ('Recall', recall_score, False)]:
        point = fn(y_test, proba if use_proba else pred)
        lo, hi = bootstrap_ci(y_test, proba, thr, fn)
        row[label] = f"{point:.4f} [{lo:.4f}\u2013{hi:.4f}]"
    rows_cw.append(row)
    print(f"    ROC-AUC={row['ROC-AUC']}  PR-AUC={row['PR-AUC']}  F1={row['F1']} | {(time.time()-t0)/60:.1f} min")

results_cw_df = pd.DataFrame(rows_cw)
results_cw_df.to_csv(OUTPUT_DIR / "test_results_cw.csv", index=False)
print("\n>>> Resultados class_weight:")
print(results_cw_df[['Modelo', 'Estratégia', 'Limiar', 'ROC-AUC', 'PR-AUC', 'F1']].to_string(index=False))

# =============================================================================
# CÉLULA C — comparação SMOTENC vs class_weight
# =============================================================================
print("\n" + "="*70)
print("CÉLULA C: Comparação SMOTENC vs class_weight")
print("="*70)

def _pt(val):
    return float(str(val).split(' ')[0])

smote_rows = results_df.copy()
smote_rows['Estratégia'] = 'SMOTENC'
cmp = pd.concat([smote_rows, results_cw_df], ignore_index=True)

for m in ['ROC-AUC', 'PR-AUC', 'F1']:
    cmp[m + '_v'] = cmp[m].apply(_pt)

models_order = ['Gradient Boosting', 'Random Forest', 'Logistic Regression']
x, width = np.arange(len(models_order)), 0.35
colors = {'SMOTENC': '#4878CF', 'class_weight': '#6ACC65'}

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
for ax, m in zip(axes, ['ROC-AUC', 'PR-AUC', 'F1']):
    for i, (strat, col) in enumerate(colors.items()):
        vals = [cmp[(cmp['Modelo'] == n) & (cmp['Estratégia'] == strat)][m + '_v'].values[0]
                for n in models_order]
        ax.bar(x + (i - 0.5) * width, vals, width, label=strat, color=col, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(['GB', 'RF', 'LR'], fontsize=10)
    ax.set_ylim(max(0, min(cmp[m + '_v']) - 0.03), min(1, max(cmp[m + '_v']) + 0.03))
    ax.set_title(m)
    ax.legend()

fig.suptitle('SMOTENC vs class_weight — métricas no conjunto de teste', fontsize=12)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "figures" / "smotenc_vs_cw.png", dpi=150)
plt.close()
print(">>> Figura salva: figures/smotenc_vs_cw.png")

cmp.to_csv(OUTPUT_DIR / "comparison_smotenc_vs_cw.csv", index=False)

print("\n=== SMOTENC ===")
print(results_df[['Modelo', 'Limiar', 'ROC-AUC', 'PR-AUC', 'F1', 'Recall', 'Precision']].to_string(index=False))
print("\n=== class_weight (GBMWithSampleWeight / RF / LR) ===")
print(results_cw_df[['Modelo', 'Estratégia', 'Limiar', 'ROC-AUC', 'PR-AUC', 'F1', 'Recall', 'Precision']].to_string(index=False))

elapsed_total = (time.time() - t0_total) / 60
print(f"\n>>> CONCLUÍDO em {elapsed_total:.1f} min")
print("Arquivos gerados:")
print("  t2_outputs/best_hyperparameters_cw.json")
print("  t2_outputs/best_cv_scores_cw.json")
print("  t2_outputs/test_results_cw.csv")
print("  t2_outputs/comparison_smotenc_vs_cw.csv")
print("  t2_outputs/figures/smotenc_vs_cw.png")
print("  t2_outputs/models/*_cw.joblib")
