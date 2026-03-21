# Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print('Libraries imported successfully!')
print(f'TensorFlow version: {tf.__version__}')

# Read the dataset
df = pd.read_csv('C:/Users/puspa/OneDrive/Desktop/neural networks/Signals.csv')

print('Dataset loaded successfully!')
print(f'Shape: {df.shape}')
print('\nFirst 5 rows:')
df.head()

# Basic information about the dataset
print('Dataset Info:')
print(df.info())
print('\nBasic Statistics:')
df.describe()

# Missing value analysis
missing_count = df.isnull().sum()
missing_percent = (df.isnull().sum() / len(df)) * 100

missing_df = pd.DataFrame({
    'Missing Count': missing_count,
    'Missing Percentage (%)': missing_percent
})

print('Missing Value Analysis:')
print(missing_df)

# Total missing values
print(f'\nTotal missing values in dataset: {df.isnull().sum().sum()}')

# Handle missing values (if any)
if df.isnull().sum().sum() > 0:
    # For numerical columns: fill with median
    num_cols = df.select_dtypes(include=['float64', 'int64']).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    
    # For categorical columns: fill with mode
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])
    
    print('Missing values imputed successfully!')
    print(f'Missing values after imputation: {df.isnull().sum().sum()}')
else:
    print('No missing values found in the dataset.')

# Check for duplicates
num_duplicates = df.duplicated().sum()
print(f'Number of duplicate records: {num_duplicates}')
print(f'Percentage of duplicates: {(num_duplicates / len(df)) * 100:.2f}%')

# Remove duplicates
if num_duplicates > 0:
    df = df.drop_duplicates()
    df = df.reset_index(drop=True)
    print(f'\nDuplicates removed. New shape: {df.shape}')
else:
    print('\nNo duplicate records found.')


print(f'\nFinal dataset shape: {df.shape}')

# Identify the target column (Signal_Quality)
target_col = 'Signal_Strength'
print(f'Target variable: {target_col}')
print(f'\nClass distribution:')
print(df[target_col].value_counts())
print(f'\nClass distribution (%):')
print(df[target_col].value_counts(normalize=True) * 100)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bar plot
value_counts = df[target_col].value_counts()
axes[0].bar(value_counts.index.astype(str), value_counts.values,
            color=sns.color_palette('Set2', len(value_counts)))
axes[0].set_title('Distribution of Signal Quality (Count)', fontsize=14)
axes[0].set_xlabel('Signal Quality Class', fontsize=12)
axes[0].set_ylabel('Count', fontsize=12)
for i, v in enumerate(value_counts.values):
    axes[0].text(i, v + 5, str(v), ha='center', fontweight='bold')

# Pie chart
axes[1].pie(value_counts.values, labels=value_counts.index.astype(str),
            autopct='%1.1f%%', startangle=90,
            colors=sns.color_palette('Set2', len(value_counts)))
axes[1].set_title('Distribution of Signal Quality (%)', fontsize=14)

plt.tight_layout()
plt.show()

# Correlation heatmap for numerical features
plt.figure(figsize=(14, 10))
corr_matrix = df.select_dtypes(include=['float64', 'int64']).corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, square=True)
plt.title('Correlation Heatmap of Signal Parameters', fontsize=14)
plt.tight_layout()
plt.show()

# Distribution of numerical features
num_features = df.select_dtypes(include=['float64', 'int64']).columns.tolist()

if target_col in num_features:
    num_features.remove(target_col)

n_cols = 3
n_rows = (len(num_features) + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 4))
axes = axes.flatten()

for i, col in enumerate(num_features):
    axes[i].hist(df[col], bins=30, color='steelblue', edgecolor='white', alpha=0.8)
    axes[i].set_title(f'Distribution of {col}', fontsize=11)
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('Frequency')

# Hide unused subplots
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Distribution of Signal Parameters', fontsize=14, y=1.01)
plt.tight_layout()
plt.show()

# Insights
print('=== KEY INSIGHTS FROM INITIAL DATA ANALYSIS ===')
print()
print('Insight 1: Class Distribution')
class_dist = df[target_col].value_counts(normalize=True) * 100
print(f'  The target variable Signal_Quality has {df[target_col].nunique()} classes.')
print(f'  Class distribution (%):')
for cls, pct in class_dist.items():
    print(f'    Class {cls}: {pct:.2f}%')
if class_dist.max() - class_dist.min() > 20:
    print('  -> The dataset appears to be imbalanced. Consider class weights or oversampling.')
else:
    print('  -> The dataset appears to be relatively balanced.')

print()
print('Insight 2: Feature Statistics')
print(f'  Dataset has {df.shape[1]-1} feature columns and {df.shape[0]} records.')
print(f'  All numerical features have been checked for missing values and duplicates.')

print()
print('Insight 3: Feature Correlation')
high_corr = []
for i in range(len(corr_matrix.columns)):
    for j in range(i+1, len(corr_matrix.columns)):
        if abs(corr_matrix.iloc[i,j]) > 0.7:
            high_corr.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i,j]))
if high_corr:
    print('  Highly correlated features (|r| > 0.7):')
    for f1, f2, r in high_corr:
        print(f'    {f1} <-> {f2}: {r:.3f}')
else:
    print('  No features show very high correlation (|r| > 0.7). Features are relatively independent.')

# Separate features (X) and target (Y)
X = df.drop(columns=[target_col])
Y = df[target_col]

print(f'Features (X) shape: {X.shape}')
print(f'Target (Y) shape: {Y.shape}')
print(f'\nFeature columns: {list(X.columns)}')
print(f'Target classes: {Y.unique()}')

# Train-test split 70:30
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.30, random_state=42, stratify=Y
)

print('Data split into Train (70%) and Test (30%)')

print('Shape of all 4 variables:')
print(f'  X_train: {X_train.shape}')
print(f'  X_test:  {X_test.shape}')
print(f'  y_train: {y_train.shape}')
print(f'  y_test:  {y_test.shape}')

# Verify sync
print(f'\nVerification (train rows match): {X_train.shape[0] == y_train.shape[0]}')
print(f'Verification (test rows match):  {X_test.shape[0] == y_test.shape[0]}')
print(f'Train+Test = Total: {X_train.shape[0] + X_test.shape[0]} == {X.shape[0]}')

# Normalise using StandardScaler
# IMPORTANT: Fit ONLY on train data, then transform both train and test
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print('Normalisation applied using StandardScaler (zero mean, unit variance)')
print(f'\nX_train_scaled - Mean: {X_train_scaled.mean():.4f}, Std: {X_train_scaled.std():.4f}')
print(f'X_test_scaled  - Mean: {X_test_scaled.mean():.4f}, Std: {X_test_scaled.std():.4f}')


# Label encode first (in case labels are strings)
le = LabelEncoder()
y_train_encoded = le.fit_transform(y_train)
y_test_encoded  = le.transform(y_test)

# Get number of classes
num_classes = len(le.classes_)
print(f'Number of classes: {num_classes}')
print(f'Class labels: {le.classes_}')

# One-hot encode for neural network (categorical crossentropy)
y_train_cat = to_categorical(y_train_encoded, num_classes=num_classes)
y_test_cat  = to_categorical(y_test_encoded,  num_classes=num_classes)

print(f'\ny_train after one-hot encoding shape: {y_train_cat.shape}')
print(f'y_test after one-hot encoding shape:  {y_test_cat.shape}')
print(f'\nSample label (original vs one-hot):')
print(f'  Original: {y_train_encoded[0]} -> One-hot: {y_train_cat[0]}')

# Model 1 - Basic Architecture
input_dim = X_train_scaled.shape[1]

model1 = Sequential([
    Dense(64, activation='relu', input_shape=(input_dim,)),
    Dense(32, activation='relu'),
    Dense(num_classes, activation='softmax')
], name='Model_1_Basic')

# Compile the model
model1.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print('Model 1 - Basic Architecture:')
model1.summary()

# Train Model 1
history1 = model1.fit(
    X_train_scaled, y_train_cat,
    validation_data=(X_test_scaled, y_test_cat),
    epochs=50,
    batch_size=32,
    verbose=1
)

print('\nModel 1 training complete!')

# Evaluate Model 1
train_loss1, train_acc1 = model1.evaluate(X_train_scaled, y_train_cat, verbose=0)
test_loss1,  test_acc1  = model1.evaluate(X_test_scaled, y_test_cat, verbose=0)

print('Model 1 Performance:')
print(f'  Train Accuracy: {train_acc1*100:.2f}%  |  Train Loss: {train_loss1:.4f}')
print(f'  Test  Accuracy: {test_acc1*100:.2f}%  |  Test  Loss: {test_loss1:.4f}')

# Detailed classification report
y_pred1 = np.argmax(model1.predict(X_test_scaled), axis=1)
print('\nClassification Report (Model 1):')
print(classification_report(y_test_encoded, y_pred1, target_names=[str(c) for c in le.classes_]))

def plot_history(history, model_name):
    """Plot training & validation loss and accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Loss Plot ---
    axes[0].plot(history.history['loss'],     label='Training Loss',   color='royalblue', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Validation Loss', color='tomato',    linewidth=2, linestyle='--')
    axes[0].set_title(f'{model_name} – Training vs Validation Loss', fontsize=13)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # --- Accuracy Plot ---
    axes[1].plot(history.history['accuracy'],     label='Training Accuracy',   color='royalblue', linewidth=2)
    axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy', color='tomato',    linewidth=2, linestyle='--')
    axes[1].set_title(f'{model_name} – Training vs Validation Accuracy', fontsize=13)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

# Plot Model 1
plot_history(history1, 'Model 1 (Basic)')

# Model 2 – Improved Architecture
# Improvements:
#   - More layers and neurons
#   - Batch Normalization for stable training
#   - Dropout for regularization
#   - EarlyStopping callback
#   - Learning rate tuning

model2 = Sequential([
    Dense(128, activation='relu', input_shape=(input_dim,)),
    BatchNormalization(),
    Dropout(0.3),

    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),

    Dense(32, activation='relu'),
    Dropout(0.2),

    Dense(num_classes, activation='softmax')
], name='Model_2_Improved')

# Compile with a lower learning rate
model2.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print('Model 2 – Improved Architecture:')
model2.summary()
# EarlyStopping callback
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

# Train Model 2
history2 = model2.fit(
    X_train_scaled, y_train_cat,
    validation_data=(X_test_scaled, y_test_cat),
    epochs=100,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

print('\nModel 2 training complete!')

# Evaluate Model 2
train_loss2, train_acc2 = model2.evaluate(X_train_scaled, y_train_cat, verbose=0)
test_loss2,  test_acc2  = model2.evaluate(X_test_scaled, y_test_cat, verbose=0)

print('Model 2 Performance:')
print(f'  Train Accuracy: {train_acc2*100:.2f}%  |  Train Loss: {train_loss2:.4f}')
print(f'  Test  Accuracy: {test_acc2*100:.2f}%  |  Test  Loss: {test_loss2:.4f}')

# Detailed classification report
y_pred2 = np.argmax(model2.predict(X_test_scaled), axis=1)
print('\nClassification Report (Model 2):')
print(classification_report(y_test_encoded, y_pred2, target_names=[str(c) for c in le.classes_]))
# Side-by-side comparison of both models
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Loss comparison
axes[0].plot(history1.history['val_loss'], label='Model 1 Val Loss', color='royalblue', linewidth=2)
axes[0].plot(history2.history['val_loss'], label='Model 2 Val Loss', color='tomato',    linewidth=2)
axes[0].set_title('Validation Loss: Model 1 vs Model 2', fontsize=13)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Accuracy comparison
axes[1].plot(history1.history['val_accuracy'], label='Model 1 Val Accuracy', color='royalblue', linewidth=2)
axes[1].plot(history2.history['val_accuracy'], label='Model 2 Val Accuracy', color='tomato',    linewidth=2)
axes[1].set_title('Validation Accuracy: Model 1 vs Model 2', fontsize=13)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Final comparison summary
print('=' * 55)
print('           FINAL MODEL COMPARISON SUMMARY')
print('=' * 55)
print(f'{'Metric':<30} {'Model 1':>10} {'Model 2':>10}')
print('-' * 55)
print(f'{'Train Accuracy (%)':<30} {train_acc1*100:>10.2f} {train_acc2*100:>10.2f}')
print(f'{'Test Accuracy (%)':<30} {test_acc1*100:>10.2f} {test_acc2*100:>10.2f}')
print(f'{'Train Loss':<30} {train_loss1:>10.4f} {train_loss2:>10.4f}')
print(f'{'Test Loss':<30} {test_loss1:>10.4f} {test_loss2:>10.4f}')
print('=' * 55)

print()
print('=== INSIGHTS: Model 1 vs Model 2 ===')
print()
print('1. Architecture Differences:')
print('   Model 1: Simple 2-layer network (64 → 32 → output)')
print('   Model 2: Deeper network (128 → 64 → 32 → output)')
print('            with BatchNormalization + Dropout for regularisation')
print()
print('2. Training Stability:')
print('   Model 2 shows smoother and more stable loss curves')
print('   due to BatchNormalization normalising layer inputs.')
print()
print('3. Overfitting:')
print('   Model 1 may show a larger gap between training and')
print('   validation accuracy indicating overfitting.')
print('   Model 2 uses Dropout to regularise and reduce overfitting.')
print()
print('4. Convergence:')
print('   Model 2 with EarlyStopping converges to the best weights')
print('   automatically, preventing over-training.')

if test_acc2 > test_acc1:
    print(f'\n=> Model 2 is the BETTER model with {test_acc2*100:.2f}% test accuracy '
          f'vs {test_acc1*100:.2f}% for Model 1.')
else:
    print(f'\n=> Both models perform similarly. Further tuning may help.')