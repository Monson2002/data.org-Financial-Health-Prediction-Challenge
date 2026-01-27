import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier, RandomForestClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.base import BaseEstimator, ClassifierMixin

import warnings
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)

# Load Data
TRAIN_PATH = '../../data/Train.csv'
TEST_PATH = '../../data/Test.csv'

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print(f"Train shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")

def engineer_features(df):
    df_fe = df.copy()
    
    # --- Financial Ratios ---
    # Fill NaNs with median for ratio calculation safely
    for col in ['business_expenses', 'personal_income', 'business_turnover']:
        df_fe[col] = df_fe[col].fillna(df_fe[col].median())
    
    # Operational Efficiency: Turnover per unit of expense
    df_fe['operational_efficiency'] = df_fe['business_turnover'] / (df_fe['business_expenses'] + 1.0)
    
    # Savings Potential: Income - Expenses
    df_fe['savings_potential'] = df_fe['personal_income'] - df_fe['business_expenses']
    
    # Safety Margin: Income / Expenses
    df_fe['safety_margin'] = df_fe['personal_income'] / (df_fe['business_expenses'] + 1.0)
    
    # --- Log Transforms ---
    # Helps with skewness in financial data
    skew_cols = ['personal_income', 'business_expenses', 'business_turnover']
    for col in skew_cols:
        df_fe[f'log_{col}'] = np.log1p(df_fe[col])
        
    # --- Composite Scores ---
    # Financial Access
    fin_access_cols = ['has_loan_account', 'has_internet_banking', 'has_debit_card', 'has_credit_card', 'has_insurance']
    def calculate_access_score(row):
        score = 0
        count = 0
        for col in fin_access_cols:
            if col in row and pd.notna(row[col]):
                count += 1
                if row[col] in ['Yes', 'Have now']:
                    score += 1
        return score / count if count > 0 else 0
    
    df_fe['financial_access_score'] = df_fe.apply(calculate_access_score, axis=1)

    # --- Age Stability ---
    if 'owner_age' in df_fe.columns and 'business_age_months' in df_fe.columns:
       df_fe['owner_business_experience'] = df_fe['owner_age'] * df_fe['business_age_months']

    # Convert object to string for pipelines
    obj_cols = df_fe.select_dtypes(include=['object']).columns
    for col in obj_cols:
        if col != 'ID' and col != 'Target':
            df_fe[col] = df_fe[col].astype(str).fillna("Missing")
            
    return df_fe

train_fe = engineer_features(train_df)
test_fe = engineer_features(test_df)

# Target Encoding (for internal modeling use)
le = LabelEncoder()
y = le.fit_transform(train_fe['Target'])
target_map = {i: label for i, label in enumerate(le.classes_)}
print("Target Mapping:", target_map)

X = train_fe.drop(['ID', 'Target'], axis=1)
X_test = test_fe.drop(['ID', 'Target'], axis=1, errors='ignore')

# Split Columns
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# --- 1. Sklearn Tree Preprocessor (OneHot) ---
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()) 
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

tree_preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

# --- 2. Fix Pipeline Classifier Compatibility ---
# VotingClassifier sometimes complains if the pipeline doesn't have _estimator_type
# We force the Pipeline to look like a Classifier
class ClassifierPipeline(ClassifierMixin, Pipeline):
    @property
    def _estimator_type(self):
        return "classifier"

# Model 1: ExtraTrees (Baseline Stability)
# Removed class_weight='balanced' as it hurt precision previously.
et_clf = ExtraTreesClassifier(
    n_estimators=1000,
    min_samples_leaf=2,
    max_features='sqrt',
    random_state=SEED,
    n_jobs=-1,
    bootstrap=False
)

# Model 2: Balanced Random Forest (Implemented via standard RF for compatibility)
# Using class_weight='balanced_subsample' achieves the same effect as BRF
# by reweighting classes based on the bootstrap sample for each tree.
brf_clf = RandomForestClassifier(
    n_estimators=800,
    min_samples_leaf=2,
    max_features='sqrt',
    class_weight='balanced_subsample',  # Key parameter for imbalance
    random_state=SEED,
    n_jobs=-1
)

# Model 3: CatBoost (Gradient Boosting Diversity)
# Wrapped to ensure Sklearn 1.6+ compatibility and proper cloning
class SklearnCatBoostClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, iterations=1000, learning_rate=0.05, depth=6, random_seed=42, verbose=0, allow_writing_files=False, **kwargs):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.random_seed = random_seed
        self.verbose = verbose
        self.allow_writing_files = allow_writing_files
        # Store kwargs to ensure clone() can copy them if needed, though explicit params are better
        self.kwargs = kwargs

    def fit(self, X, y, **kwargs):
        self.model = CatBoostClassifier(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            random_seed=self.random_seed,
            verbose=self.verbose,
            allow_writing_files=self.allow_writing_files,
            **self.kwargs
        )
        self.model.fit(X, y, **kwargs)
        self.classes_ = self.model.classes_
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)
    
    # Sklearn 1.6+ tag compatibility
    def __sklearn_tags__(self):
        return super().__sklearn_tags__()

cb_clf = SklearnCatBoostClassifier(
    iterations=1000,
    learning_rate=0.05,
    depth=6,
    verbose=0,
    random_seed=SEED,
    allow_writing_files=False
)

# Model 4: LightGBM
lgbm_clf = LGBMClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=31,
    random_state=SEED,
    n_jobs=-1,
    verbose=-1
)

# Create Pipelines using the custom ClassifierPipeline wrapper to fix the error
pipe_et = ClassifierPipeline([('preprocessor', tree_preprocessor), ('model', et_clf)])
pipe_brf = ClassifierPipeline([('preprocessor', tree_preprocessor), ('model', brf_clf)])
pipe_cb = ClassifierPipeline([('preprocessor', tree_preprocessor), ('model', cb_clf)])
pipe_lgbm = ClassifierPipeline([('preprocessor', tree_preprocessor), ('model', lgbm_clf)])

# --- Voting Ensemble ---
# Weighted Voting: Giving ET most weight for stability, BRF/CB for correction
voting_clf = VotingClassifier(
    estimators=[
        ('et', pipe_et),
        ('brf', pipe_brf),
        ('cb', pipe_cb),
        ('lgbm', pipe_lgbm)
    ],
    voting='soft',
    n_jobs=1,  # Set n_jobs=1 here to avoid nested parallelism issues with joblib
    weights=[2, 1, 1, 1]  # 40% ET, 20% BRF, 20% CB, 20% LGBM
)

print("Starting Cross-Validation (Voting Ensemble)...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scores = cross_val_score(voting_clf, X, y, cv=cv, scoring='f1_macro', n_jobs=1, verbose=2)

print(f"CV F1 Scores: {scores}")
print(f"Mean CV F1: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")

# Fit on full data
print("Retraining on full dataset...")
voting_clf.fit(X, y)

# Predict on Test
print("Predicting on Test set...")
test_probs = voting_clf.predict_proba(X_test)
test_preds = np.argmax(test_probs, axis=1) # Get index of max prob
test_preds_labels = le.inverse_transform(test_preds)

# Create Submission
submission = pd.DataFrame({'ID': test_df['ID'], 'Target': test_preds_labels})
submission.to_csv('submission_ensemble_improved.csv', index=False)
print("Submission saved to 'submission_ensemble_improved.csv'")
