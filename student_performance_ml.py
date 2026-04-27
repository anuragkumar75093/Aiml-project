import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from imblearn.over_sampling import SMOTE

# ── Save plots to the same folder as this script (works on Windows & Linux) ──
SAVE_DIR = os.path.dirname(os.path.abspath(__file__))

def save(filename):
    path = os.path.join(SAVE_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"   ✓ Saved: {path}")
    plt.close()

# ─────────────────────────────────────────────────────────────────
# STEP 1: GENERATE DATASET
# ─────────────────────────────────────────────────────────────────
print("=" * 60)
print("  STUDENT PERFORMANCE PREDICTION — ML PROJECT")
print("=" * 60)
print("\n[1/6] Generating student dataset...")

np.random.seed(42)
n = 649

data = {}
data['school']      = np.random.choice(['GP', 'MS'], n)
data['sex']         = np.random.choice(['F', 'M'], n)
data['age']         = np.random.randint(15, 22, n)
data['address']     = np.random.choice(['U', 'R'], n, p=[0.77, 0.23])
data['famsize']     = np.random.choice(['LE3', 'GT3'], n, p=[0.33, 0.67])
data['Pstatus']     = np.random.choice(['T', 'A'], n, p=[0.89, 0.11])
data['Medu']        = np.random.randint(0, 5, n)
data['Fedu']        = np.random.randint(0, 5, n)
data['studytime']   = np.random.randint(1, 5, n)
data['failures']    = np.random.choice([0,1,2,3], n, p=[0.67,0.18,0.09,0.06])
data['schoolsup']   = np.random.choice(['yes','no'], n, p=[0.3, 0.7])
data['famsup']      = np.random.choice(['yes','no'], n, p=[0.6, 0.4])
data['activities']  = np.random.choice(['yes','no'], n, p=[0.5, 0.5])
data['internet']    = np.random.choice(['yes','no'], n, p=[0.66, 0.34])
data['romantic']    = np.random.choice(['yes','no'], n, p=[0.34, 0.66])
data['famrel']      = np.random.randint(1, 6, n)
data['freetime']    = np.random.randint(1, 6, n)
data['goout']       = np.random.randint(1, 6, n)
data['Dalc']        = np.random.randint(1, 6, n)
data['Walc']        = np.random.randint(1, 6, n)
data['health']      = np.random.randint(1, 6, n)
data['absences']    = np.random.randint(0, 30, n)
data['G1']          = np.random.randint(4, 20, n)
data['G2']          = np.clip(data['G1'] + np.random.randint(-3, 4, n), 0, 20)

score = (
    0.35 * data['G1'] +
    0.45 * data['G2'] +
    0.8  * data['studytime'] -
    2.5  * data['failures'] +
    0.3  * data['Medu'] +
    np.random.normal(0, 1.5, n)
)
data['G3'] = np.clip(score.astype(int), 0, 20)
df = pd.DataFrame(data)

print(f"   ✓ Dataset shape: {df.shape}")

# ─────────────────────────────────────────────────────────────────
# STEP 2: PREPROCESSING
# ─────────────────────────────────────────────────────────────────
print("\n[2/6] Preprocessing data...")

df['target'] = (df['G3'] >= 10).astype(int)
pass_count = df['target'].sum()
fail_count = len(df) - pass_count
print(f"   ✓ Pass: {pass_count} ({pass_count/n*100:.1f}%)  |  Fail: {fail_count} ({fail_count/n*100:.1f}%)")

cat_cols = ['school','sex','address','famsize','Pstatus',
            'schoolsup','famsup','activities','internet','romantic']
le = LabelEncoder()
df_enc = df.copy()
for col in cat_cols:
    df_enc[col] = le.fit_transform(df_enc[col])

X = df_enc.drop(['G3', 'target'], axis=1)
y = df_enc['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_sm)
X_test_sc  = scaler.transform(X_test)

print(f"   ✓ After SMOTE — Train: {len(X_train_sm)}  |  Test: {len(X_test)}")

# ─────────────────────────────────────────────────────────────────
# STEP 3: TRAIN MODELS
# ─────────────────────────────────────────────────────────────────
print("\n[3/6] Training ML models...")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "SVM":                  SVC(kernel='rbf', C=10, gamma=0.1, random_state=42),
    "Gradient Boosting":    GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                                       max_depth=3, random_state=42),
    "Random Forest":        RandomForestClassifier(n_estimators=200, random_state=42),
}

results = {}
for name, model in models.items():
    use_scaled = name in ["Logistic Regression", "SVM"]
    Xtr = X_train_sc if use_scaled else X_train_sm
    Xte = X_test_sc  if use_scaled else X_test

    model.fit(Xtr, y_train_sm)
    y_pred = model.predict(Xte)

    cv_scores = cross_val_score(model, Xtr, y_train_sm, cv=5, scoring='f1')

    results[name] = {
        "model":      model,
        "y_pred":     y_pred,
        "accuracy":   accuracy_score(y_test, y_pred) * 100,
        "precision":  precision_score(y_test, y_pred, zero_division=0) * 100,
        "recall":     recall_score(y_test, y_pred, zero_division=0) * 100,
        "f1":         f1_score(y_test, y_pred, zero_division=0) * 100,
        "cv_mean":    cv_scores.mean() * 100,
        "cv_std":     cv_scores.std() * 100,
    }
    print(f"   ✓ {name:22s}  Acc: {results[name]['accuracy']:.1f}%  "
          f"F1: {results[name]['f1']:.1f}%  "
          f"CV: {results[name]['cv_mean']:.1f}±{results[name]['cv_std']:.1f}%")

best = max(results, key=lambda k: results[k]['f1'])
print(f"\n   🏆 Best model: {best}  (F1 = {results[best]['f1']:.1f}%)")

# ─────────────────────────────────────────────────────────────────
# STEP 4: VISUALISATIONS
# ─────────────────────────────────────────────────────────────────
print("\n[4/6] Generating visualizations...")

BLUE   = '#2E75B6'
DBLUE  = '#1F3864'
GREEN  = '#70AD47'
ORANGE = '#ED7D31'
GRAY   = '#BFBFBF'
COLORS = [GRAY, '#5BA3D0', ORANGE, GREEN]

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False
})

# ── Plot 1: Model Comparison ──────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle('Model Performance Comparison', fontsize=15, fontweight='bold', color=DBLUE)

short = ['LR', 'SVM', 'GB', 'RF']
for ax, metric, title in zip(axes,
                              ['accuracy', 'precision', 'f1'],
                              ['Accuracy (%)', 'Precision (%)', 'F1-Score (%)']):
    vals = [results[n][metric] for n in results]
    bars = ax.bar(short, vals, color=COLORS, edgecolor='white', linewidth=1.2, width=0.55)
    best_idx = vals.index(max(vals))
    bars[best_idx].set_color(GREEN)
    bars[best_idx].set_edgecolor(DBLUE)
    bars[best_idx].set_linewidth(2)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.4,
                f'{val:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_title(title, fontweight='bold', color=DBLUE, fontsize=11)
    ax.set_ylim(60, 105)
    ax.set_ylabel('%')

plt.tight_layout()
save('plot1_model_comparison.png')

# ── Plot 2: Confusion Matrices ────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
fig.suptitle('Confusion Matrices — All Models', fontsize=14, fontweight='bold', color=DBLUE)

for ax, (name, res) in zip(axes.flatten(), results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap='Blues',
                linewidths=0.5, xticklabels=['Fail','Pass'],
                yticklabels=['Fail','Pass'])
    ax.set_title(name, fontweight='bold', fontsize=10, color=DBLUE)
    ax.set_xlabel('Predicted', fontsize=9)
    ax.set_ylabel('Actual', fontsize=9)

plt.tight_layout()
save('plot2_confusion_matrices.png')

# ── Plot 3: Feature Importance ────────────────────────────────
rf_model    = results["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
top10       = importances.nlargest(10).sort_values()

fig, ax = plt.subplots(figsize=(9, 5))
bar_colors = [GREEN if v == top10.max() else (BLUE if v > top10.mean() else GRAY)
              for v in top10.values]
bars = ax.barh(top10.index, top10.values, color=bar_colors, edgecolor='white')
for bar, val in zip(bars, top10.values):
    ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=9)
ax.set_title('Top 10 Feature Importances (Random Forest)', fontweight='bold',
             color=DBLUE, fontsize=13)
ax.set_xlabel('Gini Importance Score')
high = mpatches.Patch(color=GREEN, label='Highest')
med  = mpatches.Patch(color=BLUE,  label='Above average')
low  = mpatches.Patch(color=GRAY,  label='Below average')
ax.legend(handles=[high, med, low], fontsize=8)
plt.tight_layout()
save('plot3_feature_importance.png')

# ── Plot 4: EDA ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Exploratory Data Analysis', fontsize=14, fontweight='bold', color=DBLUE)

axes[0].hist(df[df['target']==1]['G3'], bins=15, alpha=0.7,
             color=GREEN, label='Pass (G3≥10)', edgecolor='white')
axes[0].hist(df[df['target']==0]['G3'], bins=10, alpha=0.7,
             color='#FF4B4B', label='Fail (G3<10)', edgecolor='white')
axes[0].axvline(10, color='black', linestyle='--', linewidth=1.2)
axes[0].set_title('Final Grade Distribution', fontweight='bold', color=DBLUE)
axes[0].set_xlabel('Final Grade (G3)')
axes[0].set_ylabel('Number of Students')
axes[0].legend()

num_cols = ['G1','G2','G3','studytime','failures','absences','Medu','Fedu','age','health']
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, ax=axes[1], annot=True, fmt='.2f', cmap='coolwarm',
            mask=mask, linewidths=0.4, annot_kws={'size': 8})
axes[1].set_title('Feature Correlation Heatmap', fontweight='bold', color=DBLUE)

plt.tight_layout()
save('plot4_eda.png')

# ─────────────────────────────────────────────────────────────────
# STEP 5: FINAL REPORT
# ─────────────────────────────────────────────────────────────────
print("\n[5/6] Final Results Summary")
print("=" * 65)
print(f"{'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8}")
print("-" * 65)
for name, res in results.items():
    marker = "  ◄ BEST" if name == best else ""
    print(f"{name:<22} {res['accuracy']:>8.1f}%  {res['precision']:>8.1f}%"
          f"  {res['recall']:>7.1f}%  {res['f1']:>7.1f}%{marker}")
print("=" * 65)

print("\n[6/6] Top 5 Most Important Features:")
for i, (feat, score_val) in enumerate(importances.nlargest(5).items(), 1):
    print(f"   {i}. {feat:<18} {score_val:.4f}")

print(f"\n✅ Done! 4 plots saved to:\n   {SAVE_DIR}")
