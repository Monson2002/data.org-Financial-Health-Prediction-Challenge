import os
import optuna
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, ClassifierMixin

# --- Check for GPU ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == 'cuda':
    print(torch.cuda.get_device_name(0))

# --- 1. Determinism ---
def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)

SEED = 42
set_seed(SEED)

# Load Data
TRAIN_PATH = '../../data/Train_Preprocessed.csv'
TEST_PATH = '../../data/Test_Preprocessed.csv'

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print(train_df.shape, test_df.shape)

print(train_df.head(5))

# --- 2. Prepare Data ---
X = train_df.drop(['ID', 'Target'], axis=1)
y = train_df['Target']
X_test_final = test_df.drop(['ID'], axis=1)

# Encode Target
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# --- 3. Create Pipeline ---
categorical_cols = X.select_dtypes(include=['object', 'category']).columns
numeric_cols = X.select_dtypes(include=['number']).columns

# Preprocessing: Impute + Scale + Encode
# NN requires scaling (StandardScaler)
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ]
)


# For numeric columns, use 'median' imputation AND StandardScaler (crucial for NN).
# For categorical, dont use imputation, one_hot encode them.

# --- Define PyTorch Model ---
class DynamicMLP(nn.Module):
    def __init__(self, input_dim, hidden_layers, output_dim, activation_name='relu'):
        super(DynamicMLP, self).__init__()
        layers = []
        in_dim = input_dim

        # Activation map
        act_map = {'relu': nn.ReLU(), 'tanh': nn.Tanh()}
        activation = act_map.get(activation_name, nn.ReLU())

        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(activation)
            # Optional: Add BatchNorm or Dropout if requested, keeping simple for now
            in_dim = hidden_dim

        # Output Layer
        layers.append(nn.Linear(in_dim, output_dim))
        # No Softmax here if using CrossEntropyLoss (it includes LogSoftmax)

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

# Helper to train PyTorch model
def train_model(model, X_train, y_train, epochs, batch_size, lr, weight_decay, device, verbose=False):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(epochs):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

def eval_model(model, X_val, device):
    model.eval()
    inputs = torch.tensor(X_val, dtype=torch.float32).to(device)
    with torch.no_grad():
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
    return predicted.cpu().numpy()

# --- Optuna Objective with PyTorch ---
def objective(trial):
    # 1. Hyperparameters
    n_layers = trial.suggest_int('n_layers', 5, 10)
    layers = []
    for i in range(n_layers):
        n_units = trial.suggest_int(f'n_units_l{i}', 50, 500)
        layers.append(n_units)

    activation_name = trial.suggest_categorical('activation', ['relu', 'tanh'])
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-2, log=True)
    epochs = 100 # Fixed or tuned
    batch_size = 64

    # 2. Cross Validation Loop
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    f1_scores = []

    # We need to iterate over indices
    # X and y_encoded are defined globally from previous cells
    for train_index, val_index in skf.split(X, y_encoded):
        X_train_raw, X_val_raw = X.iloc[train_index], X.iloc[val_index]
        y_train, y_val = y_encoded[train_index], y_encoded[val_index]

        # Preprocessing
        # Fit on train, transform train & val
        X_train_processed = preprocessor.fit_transform(X_train_raw)
        X_val_processed = preprocessor.transform(X_val_raw)

        # Dimensions
        input_dim = X_train_processed.shape[1]
        output_dim = len(np.unique(y_encoded)) # Should be 3

        # Initialize Model
        model = DynamicMLP(input_dim, layers, output_dim, activation_name)

        # Train
        train_model(model, X_train_processed, y_train, epochs, batch_size, lr, weight_decay, device)

        # Evaluate
        preds = eval_model(model, X_val_processed, device)

        # Calculate F1 Weighted
        from sklearn.metrics import f1_score
        score = f1_score(y_val, preds, average='weighted')
        f1_scores.append(score)

    return np.mean(f1_scores)

# --- 5. Run Optimization ---
print("Starting Optuna Optimization...")
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=20) # 20 trials for demonstration, increase for better results

print('Number of finished trials:', len(study.trials))
print('Best trial:', study.best_trial.params)

# --- Retrain with Best Params ---
print("Retraining on full dataset with best parameters...")
best_params = study.best_params

# Reconstruct layers
n_layers = best_params['n_layers']
layers = []
for i in range(n_layers):
    layers.append(best_params[f'n_units_l{i}'])

activation_name = best_params['activation']
lr = best_params['lr']
weight_decay = best_params['weight_decay']

# 1. Preprocess FULL X
X_processed = preprocessor.fit_transform(X)
X_test_processed = preprocessor.transform(X_test_final)

# 2. Train Final Model
input_dim = X_processed.shape[1]
output_dim = len(np.unique(y_encoded))
print(f'Dims: In -> {input_dim} and Out -> {output_dim}')

final_model = DynamicMLP(input_dim, layers, output_dim, activation_name)
train_model(final_model, X_processed, y_encoded, epochs=100, batch_size=64, lr=lr, weight_decay=weight_decay, device=device)

# 3. Predict
test_predictions_encoded = eval_model(final_model, X_test_processed, device)
test_predictions = le.inverse_transform(test_predictions_encoded)

# --- Create Submission ---
submission = pd.DataFrame({
    'ID': test_df['ID'],
    'Target': test_predictions
})

print("Submission Head:")
print(submission.head())

submission.to_csv('submission_NN_Optuna_PyTorch.csv', index=False)
print("\nSaved submission_NN_Optuna_PyTorch.csv")

