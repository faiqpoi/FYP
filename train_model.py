"""
Model Development Script — Construction Delay Prediction
Dataset: construction_projects_github.csv  (5,000 rows, 12 columns)
Target: delay_risk  (Low / Medium / High)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings, os, pickle, json
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

# ── 1. Load data ───────────────────────────────────────────────────────────────
DATA = "C:/Users/ahmad/OneDrive - Universiti Teknologi MARA/Documents/DEGREE SEM 6/FYP/Dashboard/construction_projects_github.csv"
df = pd.read_csv(DATA)
print(f"Shape: {df.shape}")
print(df.dtypes)
print("\nTarget distribution:")
print(df['delay_risk'].value_counts())
print("\nMissing values:")
print(df.isnull().sum())

# ── 2. Features & target ───────────────────────────────────────────────────────
# Features: all numeric columns except the target and delay_days (which is a result, not a predictor)
FEATURE_COLS = [
    'project_budget', 'actual_cost', 'budget_variance',
    'worker_count', 'equipment_utilization', 'safety_incidents',
    'material_delay_days', 'weather_delay_days',
    'completion_percentage', 'project_duration_days'
]
TARGET = 'delay_risk'

X = df[FEATURE_COLS].copy()
y_raw = df[TARGET].copy()

# Encode target: Low=0, Medium=1, High=2
le = LabelEncoder()
le.fit(['Low', 'Medium', 'High'])
y = le.transform(y_raw)
print(f"\nClasses: {le.classes_}  →  {list(enumerate(le.classes_))}")

# ── 3. Train/test split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain: {X_train.shape}  Test: {X_test.shape}")

# Scale features
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── 4. Train models ────────────────────────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42, n_jobs=-1),
    'XGBoost':             XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                         reg_lambda=1.0,
                                         eval_metric='mlogloss', random_state=42, n_jobs=-1),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, model in models.items():
    X_tr = X_train_s if name == 'Logistic Regression' else X_train_s
    X_te = X_test_s

    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)

    # CV F1 (macro)
    cv_f1 = cross_val_score(model, X_train_s, y_train, cv=cv,
                            scoring='f1_macro', n_jobs=-1)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec  = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1   = f1_score(y_test, y_pred, average='macro', zero_division=0)
    auc  = roc_auc_score(y_test, y_prob, multi_class='ovr', average='macro')

    results[name] = {
        'model': model,
        'accuracy': acc, 'precision': prec, 'recall': rec,
        'f1': f1, 'auc': auc,
        'cv_f1_mean': cv_f1.mean(), 'cv_f1_std': cv_f1.std(),
        'y_pred': y_pred, 'y_prob': y_prob
    }
    print(f"\n{'='*50}")
    print(f"{name}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1 Macro : {f1:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")
    print(f"  CV F1    : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

# ── 5. Identify best model ─────────────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]['f1'])
best      = results[best_name]
print(f"\n★ Best model: {best_name}  (F1={best['f1']:.4f}, AUC={best['auc']:.4f})")

# ── 6. Save artifacts ──────────────────────────────────────────────────────────
ARTIFACT_DIR = "C:/Users/ahmad/OneDrive - Universiti Teknologi MARA/Documents/DEGREE SEM 6/FYP/Dashboard/model_artifacts"
os.makedirs(ARTIFACT_DIR, exist_ok=True)

with open(f'{ARTIFACT_DIR}/best_model.pkl', 'wb') as f:
    pickle.dump(best['model'], f)
with open(f'{ARTIFACT_DIR}/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open(f'{ARTIFACT_DIR}/label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

# Save individual models so app can let user choose
for name, res in results.items():
    fname = name.lower().replace(' ', '_') + '_model.pkl'
    with open(f'{ARTIFACT_DIR}/{fname}', 'wb') as f:
        pickle.dump(res['model'], f)
    print(f"Saved {fname}")

meta = {
    'best_model_name': best_name,
    'feature_cols': FEATURE_COLS,
    'classes': list(le.classes_),
    'metrics': {
        k: {m: float(v) for m, v in results[k].items()
            if isinstance(v, (float, np.floating))}
        for k in results
    }
}
with open(f'{ARTIFACT_DIR}/model_meta.json', 'w') as f:
    json.dump(meta, f, indent=2)

print(f"\nArtifacts saved to {ARTIFACT_DIR}")

# ── 7. Confusion matrix plots ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    disp = ConfusionMatrixDisplay(cm, display_labels=le.classes_)
    disp.plot(ax=ax, colorbar=False)
    ax.set_title(f"{name}\nF1={res['f1']:.3f}", fontsize=10)
plt.tight_layout()
plt.savefig(f'{ARTIFACT_DIR}/confusion_matrices.png', dpi=120)
print("Saved confusion_matrices.png")

# ── 8. ROC curves ─────────────────────────────────────────────────────────────
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc as auc_fn

y_bin = label_binarize(y_test, classes=[0, 1, 2])
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
colors = ['#0ea5e9', '#f59e0b', '#8b5cf6']
for ax, (name, res), col in zip(axes, results.items(), colors):
    for i, cls in enumerate(le.classes_):
        fpr, tpr, _ = roc_curve(y_bin[:, i], res['y_prob'][:, i])
        a = auc_fn(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{cls} (AUC={a:.2f})", linewidth=1.8)
    ax.plot([0,1],[0,1],'k--', linewidth=0.8)
    ax.set_title(f"{name}", fontsize=10)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{ARTIFACT_DIR}/roc_curves.png', dpi=120)
print("Saved roc_curves.png")

# ── 9. Feature importance (best model) ────────────────────────────────────────
if hasattr(best['model'], 'feature_importances_'):
    imp = pd.Series(best['model'].feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.plot(kind='barh', ax=ax, color='#1a4a7a')
    ax.set_title(f"Feature Importance — {best_name}", fontsize=11)
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f'{ARTIFACT_DIR}/feature_importance.png', dpi=120)
    print("Saved feature_importance.png")

print("\nDone.")