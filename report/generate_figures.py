"""
Generate all figures for the mid-term report.
Runs both UCI and Kaggle pipelines and saves plots to figures/ directory.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
import os
warnings.filterwarnings('ignore')

FIG_DIR = 'figures'
os.makedirs(FIG_DIR, exist_ok=True)

PALETTE = {'High': '#e74c3c', 'Moderate': '#e67e22', 'Low': '#3498db', 'No extra': '#2ecc71'}
ORDER = ['High', 'Moderate', 'Low', 'No extra']

# ============================================================
# UCI DATASET
# ============================================================
print("=" * 60)
print("UCI DATASET PIPELINE")
print("=" * 60)

df_mat = pd.read_csv('../UCI_student_performance_dataset/student-mat.csv', sep=';')
df_por = pd.read_csv('../UCI_student_performance_dataset/student-por.csv', sep=';')
df_mat['subject'] = 'Math'
df_por['subject'] = 'Portuguese'
uci = pd.concat([df_mat, df_por], ignore_index=True)
uci['G1'] = pd.to_numeric(uci['G1'])
uci['G2'] = pd.to_numeric(uci['G2'])
uci['G3'] = pd.to_numeric(uci['G3'])

print(f"UCI merged shape: {uci.shape}")
print(f"  Math: {len(df_mat)}, Portuguese: {len(df_por)}")

# Target from G3 only
uci['attention_level'] = pd.qcut(uci['G3'], q=4,
    labels=['High', 'Moderate', 'Low', 'No extra'], duplicates='drop')

print(f"\nTarget distribution:")
print(uci['attention_level'].value_counts())

# --- Figure 1: UCI Target Distribution ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
counts = uci['attention_level'].value_counts().reindex(ORDER)
colors = [PALETTE[l] for l in ORDER]
axes[0].bar(ORDER, counts.values, color=colors, edgecolor='black', linewidth=0.5)
axes[0].set_title('Target Class Counts', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Number of Students')
axes[0].set_xlabel('Attention Level')
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 5, str(v), ha='center', fontweight='bold')

axes[1].pie(counts.values, labels=ORDER, colors=colors,
    autopct='%1.1f%%', startangle=90, textprops={'fontsize': 11})
axes[1].set_title('Attention Level Proportions', fontsize=13, fontweight='bold')
plt.suptitle('UCI Dataset — Target Variable Distribution', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/uci_target_dist.pdf', bbox_inches='tight', dpi=150)
plt.close()
print("Saved: uci_target_dist.pdf")

# --- Figure 2: UCI Grade Distributions ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, col in enumerate(['G1', 'G2', 'G3']):
    for level in ORDER:
        subset = uci[uci['attention_level'] == level]
        axes[i].hist(subset[col], bins=20, alpha=0.5, label=level, color=PALETTE[level])
    axes[i].set_title(f'{col} Distribution by Attention Level', fontsize=13, fontweight='bold')
    axes[i].set_xlabel(f'{col} Grade (0–20)')
    axes[i].set_ylabel('Frequency')
    axes[i].legend()
plt.suptitle('UCI Dataset — Grade Distributions', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/uci_grade_dist.pdf', bbox_inches='tight', dpi=150)
plt.close()
print("Saved: uci_grade_dist.pdf")

# --- Figure 3: UCI Correlation Heatmap ---
numeric_cols = uci.select_dtypes(include=[np.number]).columns
fig, ax = plt.subplots(figsize=(12, 10))
corr = uci[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
    center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
    annot_kws={'size': 7}, ax=ax)
ax.set_title('UCI Dataset — Correlation Heatmap (Numerical Features)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/uci_corr_heatmap.pdf', bbox_inches='tight', dpi=150)
plt.close()
print("Saved: uci_corr_heatmap.pdf")

# --- UCI Preprocessing & Modeling ---
leak_cols = ['G2', 'G3']
noisy_cols = ['nursery']
df_model = uci.drop(columns=[c for c in leak_cols + noisy_cols if c in uci.columns])

df_model['parent_edu_total'] = df_model['Medu'] + df_model['Fedu']
df_model['parent_edu_product'] = df_model['Medu'] * df_model['Fedu']
df_model['total_alcohol'] = df_model['Dalc'] + df_model['Walc']
df_model['study_freetime_ratio'] = df_model['studytime'] / (df_model['freetime'] + 1)
df_model['social_engagement'] = df_model['freetime'] + df_model['goout']
df_model['has_failures'] = (df_model['failures'] > 0).astype(int)
df_model['good_habits'] = df_model['studytime'] * (6 - df_model['total_alcohol'])
df_model['any_support'] = (
    (df_model['schoolsup'] == 'yes').astype(int) |
    (df_model['famsup'] == 'yes').astype(int) |
    (df_model['paid'] == 'yes').astype(int)
).astype(int)

X = df_model.drop(columns=['attention_level'])
y = df_model['attention_level']

binary_cols = ['schoolsup', 'famsup', 'paid', 'activities', 'higher', 'internet', 'romantic']
for col in binary_cols:
    X[col] = (X[col] == 'yes').astype(int)
cat_cols = X.select_dtypes(include=['object']).columns.tolist()
X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True)

le_uci = LabelEncoder()
y_encoded = le_uci.fit_transform(y)

X_train_u, X_test_u, y_train_u, y_test_u = train_test_split(
    X_encoded, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded)

print(f"\nFeature matrix: {X_encoded.shape}")
print(f"Train: {X_train_u.shape[0]}, Test: {X_test_u.shape[0]}")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

pipe_uci = Pipeline([
    ('scaler', StandardScaler()),
    ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
    ('selector', SelectKBest(f_classif)),
    ('classifier', LogisticRegression(solver='lbfgs', class_weight='balanced', max_iter=5000, random_state=42))
])

param_grid = {
    'selector__k': [30, 50, 75, 100],
    'classifier__C': [0.01, 0.1, 1, 10, 100]
}

print("\nRunning GridSearchCV (5-fold)...")
grid_uci = GridSearchCV(pipe_uci, param_grid, cv=skf, scoring='accuracy', n_jobs=1, refit=True)
grid_uci.fit(X_train_u, y_train_u)

y_pred_u = grid_uci.best_estimator_.predict(X_test_u)

print(f"Best params: {grid_uci.best_params_}")
print(f"Best CV accuracy: {grid_uci.best_score_:.4f}")
print(f"Test accuracy: {accuracy_score(y_test_u, y_pred_u):.4f}")

cv_detail = cross_validate(grid_uci.best_estimator_, X_train_u, y_train_u,
    cv=skf, scoring=['accuracy', 'f1_macro'], return_train_score=True)

print(f"\nPer-fold CV:")
for i in range(5):
    print(f"  Fold {i+1}: test_acc={cv_detail['test_accuracy'][i]:.4f}, test_f1={cv_detail['test_f1_macro'][i]:.4f}")
print(f"  Mean CV Acc: {cv_detail['test_accuracy'].mean():.4f} (+/- {cv_detail['test_accuracy'].std():.4f})")
print(f"  Mean CV F1:  {cv_detail['test_f1_macro'].mean():.4f} (+/- {cv_detail['test_f1_macro'].std():.4f})")

uci_report = classification_report(y_test_u, y_pred_u, target_names=le_uci.classes_, output_dict=True)
print(f"\nClassification Report:")
print(classification_report(y_test_u, y_pred_u, target_names=le_uci.classes_))

# --- Figure 4: UCI Confusion Matrix ---
fig, ax = plt.subplots(figsize=(8, 6))
cm = confusion_matrix(y_test_u, y_pred_u)
disp = ConfusionMatrixDisplay(cm, display_labels=le_uci.classes_)
disp.plot(cmap='Blues', ax=ax, values_format='d')
ax.set_title('UCI Dataset — Confusion Matrix (Logistic Regression)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/uci_confusion_matrix.pdf', bbox_inches='tight', dpi=150)
plt.close()
print("Saved: uci_confusion_matrix.pdf")

# --- Figure 5: UCI Cross-Validation Performance ---
fig, ax = plt.subplots(figsize=(8, 5))
folds = range(1, 6)
ax.plot(folds, cv_detail['test_accuracy'], 'o-', color='#2980b9', label='Test Accuracy', linewidth=2, markersize=8)
ax.plot(folds, cv_detail['test_f1_macro'], 's-', color='#e74c3c', label='Test F1 Macro', linewidth=2, markersize=8)
ax.plot(folds, cv_detail['train_accuracy'], '^--', color='#2980b9', alpha=0.5, label='Train Accuracy', linewidth=1.5)
ax.axhline(y=cv_detail['test_accuracy'].mean(), color='#2980b9', linestyle=':', alpha=0.7,
    label=f'Mean Acc: {cv_detail["test_accuracy"].mean():.3f}')
ax.axhline(y=cv_detail['test_f1_macro'].mean(), color='#e74c3c', linestyle=':', alpha=0.7,
    label=f'Mean F1: {cv_detail["test_f1_macro"].mean():.3f}')
ax.set_xlabel('Fold', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('UCI Dataset — 5-Fold Cross-Validation Performance', fontsize=14, fontweight='bold')
ax.set_xticks(folds)
ax.legend(fontsize=10)
ax.set_ylim(0.3, 0.9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/uci_cv_folds.pdf', bbox_inches='tight', dpi=150)
plt.close()
print("Saved: uci_cv_folds.pdf")

# --- Figure 6: UCI Feature Importance ---
best_est = grid_uci.best_estimator_
poly = best_est.named_steps['poly']
selector = best_est.named_steps['selector']
classifier = best_est.named_steps['classifier']

scaler_out = best_est.named_steps['scaler'].transform(X_train_u)
poly_features = poly.get_feature_names_out(X_encoded.columns.tolist())
selected_mask = selector.get_support()
selected_names = [poly_features[i] for i in range(len(poly_features)) if selected_mask[i]]

coef_abs = np.abs(classifier.coef_).mean(axis=0)
top_k = 15
top_idx = np.argsort(coef_abs)[-top_k:]
top_names = [selected_names[i] for i in top_idx]
top_vals = coef_abs[top_idx]

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(range(top_k), top_vals, color='#3498db', edgecolor='black', linewidth=0.5)
ax.set_yticks(range(top_k))
ax.set_yticklabels(top_names, fontsize=9)
ax.set_xlabel('Mean |Coefficient| Across Classes', fontsize=11)
ax.set_title('UCI Dataset — Top 15 Feature Importances (Logistic Regression)', fontsize=13, fontweight='bold')
ax.grid(True, axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/uci_feature_importance.pdf', bbox_inches='tight', dpi=150)
plt.close()
print("Saved: uci_feature_importance.pdf")


# ============================================================
# KAGGLE DATASET
# ============================================================
print("\n" + "=" * 60)
print("KAGGLE DATASET PIPELINE")
print("=" * 60)

kgl = pd.read_csv('../Kaggle_Student_performance_data.csv')
print(f"Kaggle shape: {kgl.shape}")

kgl['attention_level'] = pd.qcut(kgl['GPA'], q=4,
    labels=['High', 'Moderate', 'Low', 'No extra'])

print(f"\nTarget distribution:")
print(kgl['attention_level'].value_counts())

# --- Figure 7: Kaggle Target Distribution ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
counts_k = kgl['attention_level'].value_counts().reindex(ORDER)
axes[0].bar(ORDER, counts_k.values, color=colors, edgecolor='black', linewidth=0.5)
axes[0].set_title('Target Class Counts', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Number of Students')
axes[0].set_xlabel('Attention Level')
for i, v in enumerate(counts_k.values):
    axes[0].text(i, v + 5, str(v), ha='center', fontweight='bold')
axes[1].pie(counts_k.values, labels=ORDER, colors=colors,
    autopct='%1.1f%%', startangle=90, textprops={'fontsize': 11})
axes[1].set_title('Attention Level Proportions', fontsize=13, fontweight='bold')
plt.suptitle('Kaggle Dataset — Target Variable Distribution', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/kaggle_target_dist.pdf', bbox_inches='tight', dpi=150)
plt.close()
print("Saved: kaggle_target_dist.pdf")

# --- Figure 8: Kaggle Correlation Heatmap ---
feature_cols_k = ['Age', 'Gender', 'Ethnicity', 'ParentalEducation', 'StudyTimeWeekly',
    'Absences', 'Tutoring', 'ParentalSupport', 'Extracurricular', 'Sports', 'Music',
    'Volunteering', 'GPA']
fig, ax = plt.subplots(figsize=(10, 8))
corr_k = kgl[feature_cols_k].corr()
mask_k = np.triu(np.ones_like(corr_k, dtype=bool))
sns.heatmap(corr_k, mask=mask_k, annot=True, fmt='.2f', cmap='coolwarm',
    center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
    annot_kws={'size': 8}, ax=ax)
ax.set_title('Kaggle Dataset — Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/kaggle_corr_heatmap.pdf', bbox_inches='tight', dpi=150)
plt.close()
print("Saved: kaggle_corr_heatmap.pdf")

# --- Kaggle Modeling ---
drop_cols_k = ['StudentID', 'GPA', 'GradeClass']
X_k = kgl.drop(columns=drop_cols_k + ['attention_level'])
y_k = kgl['attention_level']

le_kgl = LabelEncoder()
y_k_enc = le_kgl.fit_transform(y_k)

X_train_k, X_test_k, y_train_k, y_test_k = train_test_split(
    X_k, y_k_enc, test_size=0.3, random_state=42, stratify=y_k_enc)

scaler_k = StandardScaler()
X_train_ks = scaler_k.fit_transform(X_train_k)
X_test_ks = scaler_k.transform(X_test_k)

lr_k = LogisticRegression(solver='lbfgs', class_weight='balanced', max_iter=5000, random_state=42, C=1.0)
lr_k.fit(X_train_ks, y_train_k)
y_pred_k = lr_k.predict(X_test_ks)

print(f"\nKaggle Train accuracy: {lr_k.score(X_train_ks, y_train_k):.4f}")
print(f"Kaggle Test accuracy: {accuracy_score(y_test_k, y_pred_k):.4f}")

kgl_report = classification_report(y_test_k, y_pred_k, target_names=le_kgl.classes_, output_dict=True)
print(f"\nClassification Report:")
print(classification_report(y_test_k, y_pred_k, target_names=le_kgl.classes_))

# --- Figure 9: Kaggle Confusion Matrix ---
fig, ax = plt.subplots(figsize=(8, 6))
cm_k = confusion_matrix(y_test_k, y_pred_k)
disp_k = ConfusionMatrixDisplay(cm_k, display_labels=le_kgl.classes_)
disp_k.plot(cmap='Blues', ax=ax, values_format='d')
ax.set_title('Kaggle Dataset — Confusion Matrix (Logistic Regression)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/kaggle_confusion_matrix.pdf', bbox_inches='tight', dpi=150)
plt.close()
print("Saved: kaggle_confusion_matrix.pdf")

# --- Figure 10: Kaggle Feature Importance ---
coef_k_abs = np.abs(lr_k.coef_).mean(axis=0)
feat_names_k = X_k.columns.tolist()
top_idx_k = np.argsort(coef_k_abs)[-12:]
top_names_k = [feat_names_k[i] for i in top_idx_k]
top_vals_k = coef_k_abs[top_idx_k]

fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(range(len(top_idx_k)), top_vals_k, color='#e67e22', edgecolor='black', linewidth=0.5)
ax.set_yticks(range(len(top_idx_k)))
ax.set_yticklabels(top_names_k, fontsize=10)
ax.set_xlabel('Mean |Coefficient| Across Classes', fontsize=11)
ax.set_title('Kaggle Dataset — Feature Importances (Logistic Regression)', fontsize=13, fontweight='bold')
ax.grid(True, axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/kaggle_feature_importance.pdf', bbox_inches='tight', dpi=150)
plt.close()
print("Saved: kaggle_feature_importance.pdf")

# --- Figure 11: Side-by-side comparison ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# UCI per-class F1
classes_u = ['High', 'Low', 'Moderate', 'No extra']
f1s_u = [uci_report[c]['f1-score'] for c in classes_u]
axes[0].bar(classes_u, f1s_u, color=[PALETTE[c] for c in classes_u], edgecolor='black', linewidth=0.5)
axes[0].axhline(y=uci_report['accuracy'], color='black', linestyle='--', label=f"Accuracy: {uci_report['accuracy']:.2f}")
axes[0].set_title('UCI Dataset — Per-Class F1 Score', fontsize=13, fontweight='bold')
axes[0].set_ylabel('F1 Score')
axes[0].set_ylim(0, 1)
axes[0].legend()

# Kaggle per-class F1
f1s_k = [kgl_report[c]['f1-score'] for c in classes_u]
axes[1].bar(classes_u, f1s_k, color=[PALETTE[c] for c in classes_u], edgecolor='black', linewidth=0.5)
axes[1].axhline(y=kgl_report['accuracy'], color='black', linestyle='--', label=f"Accuracy: {kgl_report['accuracy']:.2f}")
axes[1].set_title('Kaggle Dataset — Per-Class F1 Score', fontsize=13, fontweight='bold')
axes[1].set_ylabel('F1 Score')
axes[1].set_ylim(0, 1)
axes[1].legend()

plt.suptitle('Model Performance Comparison', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/comparison_f1.pdf', bbox_inches='tight', dpi=150)
plt.close()
print("Saved: comparison_f1.pdf")

# --- Summary ---
print("\n" + "=" * 60)
print("SUMMARY FOR REPORT")
print("=" * 60)
print(f"UCI Dataset:")
print(f"  Samples: {len(uci)} (Math: {len(df_mat)}, Portuguese: {len(df_por)})")
print(f"  Features: {X_encoded.shape[1]} (after encoding)")
print(f"  Best CV Accuracy: {grid_uci.best_score_:.4f}")
print(f"  Mean CV Accuracy: {cv_detail['test_accuracy'].mean():.4f} +/- {cv_detail['test_accuracy'].std():.4f}")
print(f"  Mean CV F1 Macro: {cv_detail['test_f1_macro'].mean():.4f} +/- {cv_detail['test_f1_macro'].std():.4f}")
print(f"  Test Accuracy: {accuracy_score(y_test_u, y_pred_u):.4f}")
print(f"  Best Params: {grid_uci.best_params_}")
print(f"\nKaggle Dataset:")
print(f"  Samples: {len(kgl)}")
print(f"  Features: {X_k.shape[1]}")
print(f"  Train Accuracy: {lr_k.score(X_train_ks, y_train_k):.4f}")
print(f"  Test Accuracy: {accuracy_score(y_test_k, y_pred_k):.4f}")

print("\nAll figures saved to figures/ directory.")
