#!/usr/bin/env python3
"""Generate Jupyter notebooks for UCI and Kaggle student performance analysis."""

import json


def to_lines(text):
    """Convert a multi-line string to notebook source format (list of strings)."""
    if text.startswith('\n'):
        text = text[1:]
    if text.endswith('\n'):
        text = text[:-1]
    lines = text.split('\n')
    if len(lines) == 1:
        return [lines[0]]
    return [line + '\n' for line in lines[:-1]] + [lines[-1]]


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': to_lines(text)}


def code(text):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': to_lines(text)}


NB_METADATA = {
    'kernelspec': {'display_name': 'Python (venv)', 'language': 'python', 'name': 'venv'},
    'language_info': {'name': 'python', 'version': '3.11.0'}
}


# =============================================================================
# UCI STUDENT PERFORMANCE NOTEBOOK
# =============================================================================
def create_uci_notebook():
    cells = []

    # --- Title ---
    cells.append(md("""\
# UCI Student Performance Dataset - Analysis Pipeline

**Objective:** Predict how much extra attention a student needs from their teacher during the semester, based on demographic, social, and school-related features.

**Target Classes (derived from G3 final grade; G1 used as early feature):**
- **No extra** — Top 25% of final grades, student performing well
- **Low** — 50–75th percentile, minor support may help
- **Moderate** — 25–50th percentile, needs moderate teacher intervention
- **High** — Bottom 25% of final grades, requires significant extra attention

**Datasets:** UCI ML Repository — Student Performance (Math + Portuguese)"""))

    # --- Imports ---
    cells.append(code("""\
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, ConfusionMatrixDisplay
import warnings
warnings.filterwarnings('ignore')

%matplotlib inline
sns.set_theme(style='whitegrid')

PALETTE = {'High': '#e74c3c', 'Moderate': '#f39c12', 'Low': '#3498db', 'No extra': '#2ecc71'}
ORDER = ['No extra', 'Low', 'Moderate', 'High']

print('All libraries loaded successfully.')"""))

    # --- Section 1: Load & Merge ---
    cells.append(md("""\
## 1. Data Loading and Merging

The UCI Student Performance dataset consists of two separate files:
- **student-mat.csv** — Math course students (395 records)
- **student-por.csv** — Portuguese course students (649 records)

We concatenate both datasets vertically and add a `subject` column to distinguish the course, giving us a unified dataset with more samples for training."""))

    cells.append(code("""\
df_mat = pd.read_csv('UCI_student_performance_dataset/student-mat.csv', sep=';')
df_por = pd.read_csv('UCI_student_performance_dataset/student-por.csv', sep=';')

print(f'Math dataset shape: {df_mat.shape}')
print(f'Portuguese dataset shape: {df_por.shape}')
print(f'\\nColumns: {list(df_mat.columns)}')

df_mat['subject'] = 'Math'
df_por['subject'] = 'Portuguese'

df = pd.concat([df_mat, df_por], ignore_index=True)
print(f'\\nMerged dataset shape: {df.shape}')
df.head()"""))

    # --- Section 2: Target Variable ---
    cells.append(md("""\
## 2. Target Variable Creation

The project goal is **early identification** of at-risk students so teachers can intervene. In practice, after the first grading period the teacher already has **G1** available. Therefore:

- **Target** is derived from **G3 (final grade)** only, using quantile-based binning into 4 balanced classes.
- **G1** (first-period grade) is kept as a feature — it is the strongest early academic signal and is realistically available at prediction time.
- **G2 and G3** are dropped from features to prevent data leakage.

| Quartile of G3 | Attention Level | Interpretation |
|:---:|:---:|:---|
| Bottom 25% (lowest final grades) | High | Requires significant extra attention |
| 25–50% | Moderate | Needs moderate teacher intervention |
| 50–75% | Low | Minor support may help |
| Top 25% (highest final grades) | No extra | Student performing well |"""))

    cells.append(code("""\
df['G1'] = pd.to_numeric(df['G1'])
df['G2'] = pd.to_numeric(df['G2'])
df['G3'] = pd.to_numeric(df['G3'])

# Target from G3 (final grade) only
df['attention_level'] = pd.qcut(
    df['G3'],
    q=4,
    labels=['High', 'Moderate', 'Low', 'No extra'],
    duplicates='drop'
)

bin_edges = pd.qcut(df['G3'], q=4, retbins=True, duplicates='drop')[1]
print('Quantile bin edges (G3 final grade):')
for i, label in enumerate(['High', 'Moderate', 'Low', 'No extra']):
    lo, hi = bin_edges[i], bin_edges[i+1]
    print(f'  {label:10s}: [{lo:.1f}, {hi:.1f}{"]+  " if i==len(bin_edges)-2 else ")"}')

print('\\nTarget Variable Distribution:')
print(df['attention_level'].value_counts())
print(f'\\nProportions:')
print(df['attention_level'].value_counts(normalize=True).round(3))
print('\\nNote: G1 (first-period grade) will be kept as an early-indicator feature.')
print('G2, G3 will be dropped from features to prevent data leakage.')"""))

    # --- Section 3: EDA ---
    cells.append(md("""\
## 3. Exploratory Data Analysis (EDA)"""))

    # 3.1 Dataset Overview
    cells.append(md("""\
### 3.1 Dataset Overview"""))

    cells.append(code("""\
print(f'Shape: {df.shape}\\n')
print('Column Data Types:')
print(df.dtypes)
print(f'\\nMissing Values: {df.isnull().sum().sum()} total missing values')
print('\\nNumerical Feature Statistics:')
df.describe()"""))

    # 3.2 Target Distribution
    cells.append(md("""\
### 3.2 Target Variable Distribution"""))

    cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.countplot(data=df, x='attention_level', order=ORDER, palette=PALETTE, ax=axes[0])
axes[0].set_title('Distribution of Attention Levels', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Attention Level')
axes[0].set_ylabel('Count')
for p in axes[0].patches:
    axes[0].annotate(f'{int(p.get_height())}',
                     (p.get_x() + p.get_width() / 2., p.get_height()),
                     ha='center', va='bottom', fontsize=11)

sizes = df['attention_level'].value_counts().reindex(ORDER)
axes[1].pie(sizes, labels=ORDER, colors=[PALETTE[k] for k in ORDER],
            autopct='%1.1f%%', startangle=90, textprops={'fontsize': 12})
axes[1].set_title('Attention Level Proportions', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.show()"""))

    # 3.3 Grade Distributions
    cells.append(md("""\
### 3.3 Grade Distributions

- **G3** (final grade) is used to derive the target variable and will be dropped before modeling.
- **G1** (first-period grade) is kept as an early-indicator feature.
- **G2** (second-period grade) is dropped to prevent leakage."""))

    cells.append(code("""\
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, col in enumerate(['G1', 'G2', 'G3']):
    for level in ORDER:
        subset = df[df['attention_level'] == level]
        axes[i].hist(subset[col], bins=20, alpha=0.5, label=level, color=PALETTE[level])
    axes[i].set_title(f'{col} Distribution by Attention Level', fontsize=13, fontweight='bold')
    axes[i].set_xlabel(f'{col} Grade (0-20)')
    axes[i].set_ylabel('Frequency')
    axes[i].legend()

plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(10, 5))
for level in ORDER:
    subset = df[df['attention_level'] == level]
    sns.kdeplot(subset['G3'], label=level, color=PALETTE[level], fill=True, alpha=0.3, ax=ax)

ax.set_title('G3 (Final Grade) Distribution by Attention Level', fontsize=14, fontweight='bold')
ax.set_xlabel('G3 Final Grade (0-20)')
ax.legend()
plt.tight_layout()
plt.show()"""))

    # 3.4 Correlation Heatmap
    cells.append(md("""\
### 3.4 Correlation Heatmap"""))

    cells.append(code("""\
numeric_cols = df.select_dtypes(include=[np.number]).columns
fig, ax = plt.subplots(figsize=(14, 11))
corr = df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            square=True, linewidths=0.5, ax=ax, cbar_kws={'shrink': 0.8})
ax.set_title('Correlation Heatmap of Numeric Features', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()"""))

    # 3.5 Demographics
    cells.append(md("""\
### 3.5 Demographic Analysis"""))

    cells.append(code("""\
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

sns.histplot(data=df, x='age', hue='attention_level', hue_order=ORDER,
             palette=PALETTE, multiple='stack', bins=8, ax=axes[0, 0])
axes[0, 0].set_title('Age Distribution by Attention Level', fontsize=13, fontweight='bold')

ct = pd.crosstab(df['sex'], df['attention_level'])[ORDER]
ct.plot(kind='bar', stacked=True, color=[PALETTE[k] for k in ORDER], ax=axes[0, 1])
axes[0, 1].set_title('Sex vs Attention Level', fontsize=13, fontweight='bold')
axes[0, 1].legend(title='Attention Level')
axes[0, 1].tick_params(axis='x', rotation=0)

ct = pd.crosstab(df['address'], df['attention_level'])[ORDER]
ct.plot(kind='bar', stacked=True, color=[PALETTE[k] for k in ORDER], ax=axes[1, 0])
axes[1, 0].set_title('Address Type vs Attention Level', fontsize=13, fontweight='bold')
axes[1, 0].legend(title='Attention Level')
axes[1, 0].tick_params(axis='x', rotation=0)

ct = pd.crosstab(df['school'], df['attention_level'])[ORDER]
ct.plot(kind='bar', stacked=True, color=[PALETTE[k] for k in ORDER], ax=axes[1, 1])
axes[1, 1].set_title('School vs Attention Level', fontsize=13, fontweight='bold')
axes[1, 1].legend(title='Attention Level')
axes[1, 1].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.show()"""))

    # 3.6 Academic & Study Habits
    cells.append(md("""\
### 3.6 Study Habits & Academic Factors"""))

    cells.append(code("""\
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

sns.countplot(data=df, x='studytime', hue='attention_level', hue_order=ORDER,
              palette=PALETTE, ax=axes[0, 0])
axes[0, 0].set_title('Weekly Study Time by Attention Level', fontsize=13, fontweight='bold')
axes[0, 0].set_xlabel('Study Time (1:<2h, 2:2-5h, 3:5-10h, 4:>10h)')

sns.countplot(data=df, x='failures', hue='attention_level', hue_order=ORDER,
              palette=PALETTE, ax=axes[0, 1])
axes[0, 1].set_title('Past Failures by Attention Level', fontsize=13, fontweight='bold')

ct = pd.crosstab(df['schoolsup'], df['attention_level'])[ORDER]
ct.plot(kind='bar', stacked=True, color=[PALETTE[k] for k in ORDER], ax=axes[1, 0])
axes[1, 0].set_title('Extra Educational Support vs Attention Level', fontsize=13, fontweight='bold')
axes[1, 0].legend(title='Attention Level')
axes[1, 0].tick_params(axis='x', rotation=0)

ct = pd.crosstab(df['higher'], df['attention_level'])[ORDER]
ct.plot(kind='bar', stacked=True, color=[PALETTE[k] for k in ORDER], ax=axes[1, 1])
axes[1, 1].set_title('Higher Education Aspiration vs Attention Level', fontsize=13, fontweight='bold')
axes[1, 1].legend(title='Attention Level')
axes[1, 1].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.show()"""))

    # 3.7 Family Background
    cells.append(md("""\
### 3.7 Family Background"""))

    cells.append(code("""\
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

sns.countplot(data=df, x='Medu', hue='attention_level', hue_order=ORDER,
              palette=PALETTE, ax=axes[0, 0])
axes[0, 0].set_title("Mother's Education by Attention Level", fontsize=13, fontweight='bold')
axes[0, 0].set_xlabel('Education (0:none, 1:primary, 2:5-9th, 3:secondary, 4:higher)')

sns.countplot(data=df, x='Fedu', hue='attention_level', hue_order=ORDER,
              palette=PALETTE, ax=axes[0, 1])
axes[0, 1].set_title("Father's Education by Attention Level", fontsize=13, fontweight='bold')

sns.countplot(data=df, x='famrel', hue='attention_level', hue_order=ORDER,
              palette=PALETTE, ax=axes[1, 0])
axes[1, 0].set_title('Family Relationship Quality by Attention Level', fontsize=13, fontweight='bold')
axes[1, 0].set_xlabel('Quality (1:very bad to 5:excellent)')

ct = pd.crosstab(df['famsize'], df['attention_level'])[ORDER]
ct.plot(kind='bar', stacked=True, color=[PALETTE[k] for k in ORDER], ax=axes[1, 1])
axes[1, 1].set_title('Family Size vs Attention Level', fontsize=13, fontweight='bold')
axes[1, 1].legend(title='Attention Level')
axes[1, 1].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.show()"""))

    # 3.8 Lifestyle Factors
    cells.append(md("""\
### 3.8 Lifestyle Factors"""))

    cells.append(code("""\
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

sns.countplot(data=df, x='freetime', hue='attention_level', hue_order=ORDER,
              palette=PALETTE, ax=axes[0, 0])
axes[0, 0].set_title('Free Time After School', fontsize=13, fontweight='bold')
axes[0, 0].set_xlabel('Free Time (1:very low to 5:very high)')

sns.countplot(data=df, x='goout', hue='attention_level', hue_order=ORDER,
              palette=PALETTE, ax=axes[0, 1])
axes[0, 1].set_title('Going Out with Friends', fontsize=13, fontweight='bold')

sns.countplot(data=df, x='Dalc', hue='attention_level', hue_order=ORDER,
              palette=PALETTE, ax=axes[1, 0])
axes[1, 0].set_title('Workday Alcohol Consumption', fontsize=13, fontweight='bold')
axes[1, 0].set_xlabel('Consumption (1:very low to 5:very high)')

sns.countplot(data=df, x='Walc', hue='attention_level', hue_order=ORDER,
              palette=PALETTE, ax=axes[1, 1])
axes[1, 1].set_title('Weekend Alcohol Consumption', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.show()"""))

    # 3.9 Absences & Health
    cells.append(md("""\
### 3.9 Absences & Health"""))

    cells.append(code("""\
fig, axes = plt.subplots(1, 3, figsize=(20, 5))

sns.boxplot(data=df, x='attention_level', y='absences', order=ORDER,
            palette=PALETTE, ax=axes[0])
axes[0].set_title('Absences by Attention Level', fontsize=13, fontweight='bold')

sns.violinplot(data=df, x='attention_level', y='absences', order=ORDER,
               palette=PALETTE, ax=axes[1])
axes[1].set_title('Absences Distribution (Violin)', fontsize=13, fontweight='bold')

sns.countplot(data=df, x='health', hue='attention_level', hue_order=ORDER,
              palette=PALETTE, ax=axes[2])
axes[2].set_title('Health Status by Attention Level', fontsize=13, fontweight='bold')
axes[2].set_xlabel('Health (1:very bad to 5:very good)')

plt.tight_layout()
plt.show()"""))

    # 3.10 Subject Distribution
    cells.append(md("""\
### 3.10 Subject-wise Distribution"""))

    cells.append(code("""\
fig, ax = plt.subplots(figsize=(8, 5))
ct = pd.crosstab(df['subject'], df['attention_level'])[ORDER]
ct.plot(kind='bar', stacked=True, color=[PALETTE[k] for k in ORDER], ax=ax)
ax.set_title('Subject vs Attention Level', fontsize=14, fontweight='bold')
ax.legend(title='Attention Level')
ax.tick_params(axis='x', rotation=0)
plt.tight_layout()
plt.show()"""))

    # --- Section 4: Preprocessing ---
    cells.append(md("""\
## 4. Data Preprocessing for Modeling

Before training the model, we:
1. **Drop** G2, G3 (data leakage) and low-signal features — **keep G1** as an early academic indicator
2. **Engineer** composite features that capture stronger academic signals
3. **Encode** binary yes/no features as 0/1 directly, then one-hot encode remaining multi-category features
4. **Encode** the target variable with LabelEncoder
5. **Split** into training (70%) and testing (30%) with stratification
6. **Standardize** all features using StandardScaler"""))

    cells.append(code("""\
# Keep G1 as early-indicator feature; drop G2, G3 (leakage), and low-signal cols
leak_cols = ['G2', 'G3']
noisy_cols = ['nursery']
df_model = df.drop(columns=[c for c in leak_cols + noisy_cols + ['avg_grade'] if c in df.columns])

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

print(f'Added 8 engineered features.')
print(f'Model dataset shape: {df_model.shape}')

X = df_model.drop(columns=['attention_level'])
y = df_model['attention_level']

binary_cols = ['schoolsup', 'famsup', 'paid', 'activities', 'higher', 'internet', 'romantic']
for col in binary_cols:
    X[col] = (X[col] == 'yes').astype(int)

cat_cols = X.select_dtypes(include=['object']).columns.tolist()
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

print(f'\\nCategorical columns for one-hot ({len(cat_cols)}): {cat_cols}')
print(f'Numerical columns ({len(num_cols)}): {num_cols}')

X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True)
print(f'\\nFeature matrix after encoding: {X_encoded.shape}')

le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f'Target classes: {list(le.classes_)}')

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
)

print(f'\\nTraining set: {X_train.shape}')
print(f'Testing set: {X_test.shape}')

print(f'\\nTraining class distribution:')
unique, counts = np.unique(y_train, return_counts=True)
for u, c in zip(unique, counts):
    print(f'  {le.classes_[u]}: {c} ({c/len(y_train)*100:.1f}%)')

print('\\nReady for modeling (scaling will be handled inside the pipeline).')"""))

    # --- Section 5: Logistic Regression ---
    cells.append(md("""\
## 5. Logistic Regression Model

We build a proper **sklearn Pipeline** to prevent data leakage and use **GridSearchCV** with **StratifiedKFold (5-fold)** for hyperparameter tuning.

**Pipeline stages:**
1. `StandardScaler` — normalize features
2. `PolynomialFeatures(degree=2, interaction_only=True)` — generate pairwise interaction features
3. `SelectKBest(f_classif)` — prune noisy features from expanded space
4. `LogisticRegression` — classifier with balanced class weights

**Tuned hyperparameters (via 5-fold Stratified CV):**
- Number of top features to keep (`k`)
- Regularization strength (`C`)"""))

    cells.append(code("""\
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_validate
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import PolynomialFeatures

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
    ('selector', SelectKBest(f_classif)),
    ('classifier', LogisticRegression(
        solver='lbfgs', class_weight='balanced', max_iter=5000, random_state=42
    ))
])

param_grid = {
    'selector__k': [30, 50, 75, 100],
    'classifier__C': [0.01, 0.1, 1, 10, 100],
}

print('Running GridSearchCV with 5-fold Stratified CV...')
print('Pipeline: Scaler -> PolyFeatures(deg=2) -> SelectKBest -> LogisticRegression')
print('=' * 65)

grid = GridSearchCV(
    pipe, param_grid, cv=skf, scoring='accuracy',
    n_jobs=-1, refit=True, return_train_score=True
)
grid.fit(X_train, y_train)

print(f'\\nBest parameters: {grid.best_params_}')
print(f'Best CV accuracy: {grid.best_score_:.4f}')

cv_detail = cross_validate(
    grid.best_estimator_, X_train, y_train, cv=skf,
    scoring=['accuracy', 'f1_macro'], return_train_score=True
)

print(f'\\n5-Fold Stratified Cross-Validation (best estimator):')
print('-' * 55)
for i in range(5):
    print(f'  Fold {i+1}: train_acc={cv_detail["train_accuracy"][i]:.4f}, '
          f'test_acc={cv_detail["test_accuracy"][i]:.4f}, '
          f'test_f1={cv_detail["test_f1_macro"][i]:.4f}')

print(f'\\n  Mean CV Accuracy:  {cv_detail["test_accuracy"].mean():.4f} (+/- {cv_detail["test_accuracy"].std():.4f})')
print(f'  Mean CV F1 Macro:  {cv_detail["test_f1_macro"].mean():.4f} (+/- {cv_detail["test_f1_macro"].std():.4f})')

y_pred = grid.best_estimator_.predict(X_test)
print(f'\\nHeld-out Test Set Accuracy: {accuracy_score(y_test, y_pred):.4f}')"""))

    # --- Section 6: Evaluation ---
    cells.append(md("""\
## 6. Model Evaluation"""))

    cells.append(code("""\
target_names = list(le.classes_)

print('Classification Report (Held-out Test Set):')
print('=' * 65)
print(classification_report(y_test, y_pred, target_names=target_names))

accuracy = accuracy_score(y_test, y_pred)
print(f'Overall Test Accuracy: {accuracy:.4f}')

fig, axes = plt.subplots(1, 2, figsize=(18, 6))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
disp.plot(cmap='Blues', ax=axes[0], values_format='d')
axes[0].set_title('Confusion Matrix', fontsize=14, fontweight='bold')

best_pipe = grid.best_estimator_
classifier = best_pipe.named_steps['classifier']
selector = best_pipe.named_steps['selector']
poly = best_pipe.named_steps['poly']

poly_names = poly.get_feature_names_out(X_encoded.columns)
selected_mask = selector.get_support()
selected_names = poly_names[selected_mask]

coef_df = pd.DataFrame(classifier.coef_, columns=selected_names, index=target_names)
top_features = coef_df.abs().mean(axis=0).nlargest(15).index
coef_df[top_features].T.plot(kind='barh', ax=axes[1], width=0.8)
axes[1].set_title('Top 15 Feature Importances\\n(Selected Polynomial Features)', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Coefficient Value')
axes[1].legend(title='Class', bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()

print(f'\\nTotal features after polynomial expansion: {len(poly_names)}')
print(f'Features selected by SelectKBest: {selector.get_support().sum()}')"""))

    # --- Summary ---
    cells.append(md("""\
## 7. Summary

This notebook demonstrated the complete ML pipeline for the UCI Student Performance dataset:

1. **Data Integration:** Merged Math and Portuguese course datasets (1,044 total records)
2. **Feature Engineering:** Created a 4-class target variable (`attention_level`) from average grades
3. **EDA:** Comprehensive exploration of demographic, academic, family, lifestyle, and health factors
4. **Baseline Model:** Multinomial Logistic Regression with balanced class weights
5. **Evaluation:** Per-class classification metrics, confusion matrix, and feature importance analysis

**Next Steps:**
- Experiment with SVM, Random Forest, and Deep Learning models
- Perform hyperparameter tuning (grid/random search)
- Feature selection based on importance scores"""))

    # Write notebook
    notebook = {'cells': cells, 'metadata': NB_METADATA, 'nbformat': 4, 'nbformat_minor': 4}
    with open('UCI_Student_Performance_Analysis.ipynb', 'w') as f:
        json.dump(notebook, f, indent=1)
    print('Created UCI_Student_Performance_Analysis.ipynb')


# =============================================================================
# KAGGLE STUDENT PERFORMANCE NOTEBOOK
# =============================================================================
def create_kaggle_notebook():
    cells = []

    # --- Title ---
    cells.append(md("""\
# Kaggle Student Performance Dataset - Analysis Pipeline

**Objective:** Predict how much extra attention a student needs from their teacher during the semester, based on demographic, behavioral, and academic engagement features.

**Target Classes (derived from GradeClass / GPA):**
- **No extra** — Grade A (GPA >= 3.5)
- **Low** — Grade B (3.0 <= GPA < 3.5)
- **Moderate** — Grade C (2.5 <= GPA < 3.0)
- **High** — Grade D or F (GPA < 2.5)

**Dataset:** Kaggle — Students Performance Dataset (2,392 records)"""))

    # --- Imports ---
    cells.append(code("""\
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, ConfusionMatrixDisplay
import warnings
warnings.filterwarnings('ignore')

%matplotlib inline
sns.set_theme(style='whitegrid')

PALETTE = {'High': '#e74c3c', 'Moderate': '#f39c12', 'Low': '#3498db', 'No extra': '#2ecc71'}
ORDER = ['No extra', 'Low', 'Moderate', 'High']

print('All libraries loaded successfully.')"""))

    # --- Section 1: Load Data ---
    cells.append(md("""\
## 1. Data Loading

The Kaggle Student Performance dataset contains 2,392 records of high school students with features covering demographics, study habits, parental involvement, and extracurricular activities."""))

    cells.append(code("""\
df = pd.read_csv('Kaggle_Student_performance_data.csv')
print(f'Dataset shape: {df.shape}')
print(f'Columns: {list(df.columns)}')
df.head()"""))

    # --- Section 2: Target Variable ---
    cells.append(md("""\
## 2. Target Variable Creation

The dataset includes `GradeClass` and `GPA` columns. We derive the attention level using **quantile-based binning** on `GPA` (`pd.qcut`), which splits students into four roughly equal-sized groups. This avoids severe class imbalance that would arise from directly mapping `GradeClass` (where ~68% of students fall into a single class).

| Quartile | Attention Level | Interpretation |
|:---:|:---:|:---|
| Bottom 25% (lowest GPA) | High | Requires significant extra attention |
| 25–50% | Moderate | Needs moderate teacher intervention |
| 50–75% | Low | Minor support may help |
| Top 25% (highest GPA) | No extra | Student performing well |

> **Note:** `GPA` and `GradeClass` will be dropped before model training to prevent data leakage."""))

    cells.append(code("""\
df['attention_level'] = pd.qcut(
    df['GPA'],
    q=4,
    labels=['High', 'Moderate', 'Low', 'No extra']
)

bin_edges = pd.qcut(df['GPA'], q=4, retbins=True)[1]
print('Quantile bin edges (GPA):')
print(f'  High:     [{bin_edges[0]:.2f}, {bin_edges[1]:.2f})')
print(f'  Moderate: [{bin_edges[1]:.2f}, {bin_edges[2]:.2f})')
print(f'  Low:      [{bin_edges[2]:.2f}, {bin_edges[3]:.2f})')
print(f'  No extra: [{bin_edges[3]:.2f}, {bin_edges[4]:.2f}]')

print('\\nTarget Variable Distribution:')
print(df['attention_level'].value_counts())
print(f'\\nProportions:')
print(df['attention_level'].value_counts(normalize=True).round(3))"""))

    # --- Section 3: EDA ---
    cells.append(md("""\
## 3. Exploratory Data Analysis (EDA)"""))

    # 3.1 Dataset Overview
    cells.append(md("""\
### 3.1 Dataset Overview"""))

    cells.append(code("""\
print(f'Shape: {df.shape}\\n')
print('Column Data Types:')
print(df.dtypes)
print(f'\\nMissing Values: {df.isnull().sum().sum()} total missing values')
print('\\nNumerical Feature Statistics:')
df.describe()"""))

    # 3.2 Target Distribution
    cells.append(md("""\
### 3.2 Target Variable Distribution"""))

    cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.countplot(data=df, x='attention_level', order=ORDER, palette=PALETTE, ax=axes[0])
axes[0].set_title('Distribution of Attention Levels', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Attention Level')
axes[0].set_ylabel('Count')
for p in axes[0].patches:
    axes[0].annotate(f'{int(p.get_height())}',
                     (p.get_x() + p.get_width() / 2., p.get_height()),
                     ha='center', va='bottom', fontsize=11)

sizes = df['attention_level'].value_counts().reindex(ORDER)
axes[1].pie(sizes, labels=ORDER, colors=[PALETTE[k] for k in ORDER],
            autopct='%1.1f%%', startangle=90, textprops={'fontsize': 12})
axes[1].set_title('Attention Level Proportions', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.show()"""))

    # 3.3 GPA Distribution
    cells.append(md("""\
### 3.3 GPA Distribution

GPA is the primary academic metric used to derive the target variable. It will be dropped before modeling."""))

    cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

sns.histplot(data=df, x='GPA', hue='attention_level', hue_order=ORDER,
             palette=PALETTE, bins=30, multiple='stack', ax=axes[0])
axes[0].set_title('GPA Distribution by Attention Level', fontsize=14, fontweight='bold')

for level in ORDER:
    subset = df[df['attention_level'] == level]
    sns.kdeplot(subset['GPA'], label=level, color=PALETTE[level], fill=True, alpha=0.3, ax=axes[1])
axes[1].set_title('GPA Density by Attention Level', fontsize=14, fontweight='bold')
axes[1].axvline(x=3.5, color='gray', linestyle='--', alpha=0.7, label='A threshold (3.5)')
axes[1].axvline(x=3.0, color='gray', linestyle='-.', alpha=0.7, label='B threshold (3.0)')
axes[1].axvline(x=2.5, color='gray', linestyle=':', alpha=0.7, label='C threshold (2.5)')
axes[1].legend()

plt.tight_layout()
plt.show()"""))

    # 3.4 Correlation Heatmap
    cells.append(md("""\
### 3.4 Correlation Heatmap"""))

    cells.append(code("""\
numeric_cols = df.select_dtypes(include=[np.number]).columns
fig, ax = plt.subplots(figsize=(12, 10))
corr = df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            square=True, linewidths=0.5, ax=ax, cbar_kws={'shrink': 0.8})
ax.set_title('Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()"""))

    # 3.5 Demographics
    cells.append(md("""\
### 3.5 Demographic Analysis"""))

    cells.append(code("""\
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.histplot(data=df, x='Age', hue='attention_level', hue_order=ORDER,
             palette=PALETTE, multiple='stack', bins=4, ax=axes[0])
axes[0].set_title('Age Distribution by Attention Level', fontsize=13, fontweight='bold')

gender_map = {0: 'Male', 1: 'Female'}
ct = pd.crosstab(df['Gender'].map(gender_map), df['attention_level'])[ORDER]
ct.plot(kind='bar', stacked=True, color=[PALETTE[k] for k in ORDER], ax=axes[1])
axes[1].set_title('Gender vs Attention Level', fontsize=13, fontweight='bold')
axes[1].legend(title='Attention Level')
axes[1].tick_params(axis='x', rotation=0)

eth_map = {0: 'Caucasian', 1: 'African Am.', 2: 'Asian', 3: 'Other'}
ct = pd.crosstab(df['Ethnicity'].map(eth_map), df['attention_level'])[ORDER]
ct.plot(kind='bar', stacked=True, color=[PALETTE[k] for k in ORDER], ax=axes[2])
axes[2].set_title('Ethnicity vs Attention Level', fontsize=13, fontweight='bold')
axes[2].legend(title='Attention Level')
axes[2].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()"""))

    # 3.6 Study Habits
    cells.append(md("""\
### 3.6 Study Habits & Absences"""))

    cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.boxplot(data=df, x='attention_level', y='StudyTimeWeekly', order=ORDER,
            palette=PALETTE, ax=axes[0])
axes[0].set_title('Weekly Study Time by Attention Level', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Hours per Week')

sns.boxplot(data=df, x='attention_level', y='Absences', order=ORDER,
            palette=PALETTE, ax=axes[1])
axes[1].set_title('Absences by Attention Level', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(10, 6))
for level in ORDER:
    subset = df[df['attention_level'] == level]
    ax.scatter(subset['StudyTimeWeekly'], subset['Absences'], label=level,
               color=PALETTE[level], alpha=0.5, s=30)
ax.set_xlabel('Weekly Study Time (hours)')
ax.set_ylabel('Absences')
ax.set_title('Study Time vs Absences by Attention Level', fontsize=14, fontweight='bold')
ax.legend(title='Attention Level')
plt.tight_layout()
plt.show()"""))

    # 3.7 Parental Involvement
    cells.append(md("""\
### 3.7 Parental Involvement"""))

    cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

edu_labels = ['None', 'High School', 'Some College', "Bachelor's", 'Higher']
edu_map = dict(enumerate(edu_labels))
ct = pd.crosstab(df['ParentalEducation'].map(edu_map), df['attention_level'])[ORDER]
ct.loc[edu_labels].plot(kind='bar', stacked=True, color=[PALETTE[k] for k in ORDER], ax=axes[0])
axes[0].set_title('Parental Education vs Attention Level', fontsize=13, fontweight='bold')
axes[0].legend(title='Attention Level')
axes[0].tick_params(axis='x', rotation=45)

sup_labels = ['None', 'Low', 'Moderate', 'High', 'Very High']
sup_map = dict(enumerate(sup_labels))
ct = pd.crosstab(df['ParentalSupport'].map(sup_map), df['attention_level'])[ORDER]
ct.loc[sup_labels].plot(kind='bar', stacked=True, color=[PALETTE[k] for k in ORDER], ax=axes[1])
axes[1].set_title('Parental Support vs Attention Level', fontsize=13, fontweight='bold')
axes[1].legend(title='Attention Level')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()"""))

    # 3.8 Extracurricular Activities
    cells.append(md("""\
### 3.8 Extracurricular Activities & Tutoring"""))

    cells.append(code("""\
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

yn_map = {0: 'No', 1: 'Yes'}
activities = ['Extracurricular', 'Sports', 'Music', 'Volunteering', 'Tutoring']
for i, act in enumerate(activities):
    ax = axes[i // 3, i % 3]
    ct = pd.crosstab(df[act].map(yn_map), df['attention_level'])[ORDER]
    ct.plot(kind='bar', stacked=True, color=[PALETTE[k] for k in ORDER], ax=ax)
    ax.set_title(f'{act} vs Attention Level', fontsize=13, fontweight='bold')
    ax.legend(title='Attention Level', fontsize=8)
    ax.tick_params(axis='x', rotation=0)

axes[1, 2].axis('off')
plt.tight_layout()
plt.show()"""))

    # --- Section 4: Preprocessing ---
    cells.append(md("""\
## 4. Data Preprocessing

Steps:
1. **Drop** `StudentID` (identifier), `GPA`, and `GradeClass` (used to derive target)
2. **Encode** target variable with LabelEncoder
3. **Split** into training (70%) and testing (30%) with stratification
4. **Standardize** features using StandardScaler

All features in this dataset are already numeric, so no categorical encoding is needed."""))

    cells.append(code("""\
drop_cols = ['StudentID', 'GPA', 'GradeClass']
df_model = df.drop(columns=drop_cols)

X = df_model.drop(columns=['attention_level'])
y = df_model['attention_level']

print(f'Feature columns: {list(X.columns)}')
print(f'Feature matrix shape: {X.shape}')
print(f'All features are numeric: {X.select_dtypes(include=[np.number]).shape[1] == X.shape[1]}')

le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f'\\nTarget classes: {list(le.classes_)}')

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
)

print(f'\\nTraining set: {X_train.shape}')
print(f'Testing set: {X_test.shape}')

print(f'\\nTraining class distribution:')
unique, counts = np.unique(y_train, return_counts=True)
for u, c in zip(unique, counts):
    print(f'  {le.classes_[u]}: {c} ({c/len(y_train)*100:.1f}%)')

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print('\\nFeatures scaled successfully.')"""))

    # --- Section 5: Logistic Regression ---
    cells.append(md("""\
## 5. Logistic Regression Model

Multinomial logistic regression with balanced class weights to handle potential class imbalance."""))

    cells.append(code("""\
lr = LogisticRegression(
    solver='lbfgs',
    class_weight='balanced',
    max_iter=1000,
    random_state=42
)

lr.fit(X_train_scaled, y_train)
y_pred = lr.predict(X_test_scaled)

print('Logistic Regression trained successfully!')
print(f'Training Accuracy: {lr.score(X_train_scaled, y_train):.4f}')
print(f'Testing Accuracy:  {lr.score(X_test_scaled, y_test):.4f}')"""))

    # --- Section 6: Evaluation ---
    cells.append(md("""\
## 6. Model Evaluation"""))

    cells.append(code("""\
target_names = list(le.classes_)

print('Classification Report:')
print('=' * 65)
print(classification_report(y_test, y_pred, target_names=target_names))

accuracy = accuracy_score(y_test, y_pred)
print(f'Overall Accuracy: {accuracy:.4f}')

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
disp.plot(cmap='Blues', ax=axes[0], values_format='d')
axes[0].set_title('Confusion Matrix', fontsize=14, fontweight='bold')

feature_names = X.columns
coef_df = pd.DataFrame(lr.coef_, columns=feature_names, index=target_names)
top_features = coef_df.abs().mean(axis=0).nlargest(10).index
coef_df[top_features].T.plot(kind='barh', ax=axes[1], width=0.8)
axes[1].set_title('Top 10 Feature Importances\\n(Mean Absolute LR Coefficients)', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Coefficient Value')
axes[1].legend(title='Class', bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()"""))

    # --- Summary ---
    cells.append(md("""\
## 7. Summary

This notebook demonstrated the complete ML pipeline for the Kaggle Student Performance dataset:

1. **Data Loading:** Loaded 2,392 student records with 14 features
2. **Feature Engineering:** Created a 4-class target variable (`attention_level`) from GradeClass
3. **EDA:** Comprehensive exploration of demographics, study habits, parental involvement, and extracurricular activities
4. **Baseline Model:** Multinomial Logistic Regression with balanced class weights
5. **Evaluation:** Per-class classification metrics, confusion matrix, and feature importance analysis

**Next Steps:**
- Experiment with SVM, Random Forest, and Deep Learning models
- Perform hyperparameter tuning
- Feature selection and engineering"""))

    # Write notebook
    notebook = {'cells': cells, 'metadata': NB_METADATA, 'nbformat': 4, 'nbformat_minor': 4}
    with open('Kaggle_Student_Performance_Analysis.ipynb', 'w') as f:
        json.dump(notebook, f, indent=1)
    print('Created Kaggle_Student_Performance_Analysis.ipynb')


if __name__ == '__main__':
    create_uci_notebook()
    create_kaggle_notebook()
    print('\nAll notebooks generated successfully!')
