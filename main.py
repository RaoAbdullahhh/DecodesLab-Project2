#  PROJECT 2: Data Classification Using AI
#  DecodeLabs Industrial Training Kit 

# STEP 1: IMPORT LIBRARIES

# Before I can do anything, I need to bring in the tools.
#
# numpy    → helps me work with numbers and arrays (like lists of data)
# pandas   → lets me view data in a nice table format (like Excel in Python)
# matplotlib & seaborn → used to draw charts and graphs
# sklearn  → this is the main AI/ML library

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# These are specific tools from sklearn I need:
from sklearn.datasets import load_iris               # loads the iris flower dataset
from sklearn.model_selection import train_test_split # splits data into train & test
from sklearn.preprocessing import StandardScaler     # scales/normalizes the data
from sklearn.neighbors import KNeighborsClassifier   # the KNN algorithm itself
from sklearn.metrics import (
    confusion_matrix,       
    classification_report,  
    f1_score,               
    accuracy_score          
)

print("=" * 60)
print("  PROJECT 2: Data Classification Using AI")
print("  DecodeLabs | My First KNN Model on Iris Dataset")
print("=" * 60)


# STEP 2: LOAD AND EXPLORE THE DATASET
# 
# It contains measurements of 150 iris flowers from 3 different species:
#   - Setosa
#   - Versicolor
#   - Virginica
#
# For each flower, 4 things were measured:
#   1. Sepal Length (cm)
#   2. Sepal Width  (cm)
#   3. Petal Length (cm)
#   4. Petal Width  (cm)
#

iris = load_iris()

# I convert the raw data into a pandas DataFrame so it's easier to read.
# A DataFrame is basically a table with rows and columns.
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = iris.target  # 0, 1, or 2 (numbers representing species)

# I'll also add a column with the actual species names so it's more readable
df['species_name'] = df['species'].map({
    0: 'Setosa',
    1: 'Versicolor',
    2: 'Virginica'
})

print("\nSTEP 2: Dataset Loaded Successfully!")
print(f"   Total rows & columns : {df.shape}  (150 flowers, 6 columns)")
print(f"   Species in dataset   : {list(df['species_name'].unique())}")
print(f"   Missing/null values  : {df.isnull().sum().sum()}  (0 is good - no missing data!)")

# Let me peek at the first 5 rows to make sure it loaded correctly
print("\n   First 5 rows of the dataset:")
print(df.head().to_string())

# I want to check if the dataset is balanced.
# This is important because an imbalanced dataset can mislead accuracy scores.
print("\n   How many flowers per species? (Ideally equal = 50 each):")
print(df['species_name'].value_counts().to_string())

# 
print("\n   Basic statistics for each feature:")
print(df.describe().round(2).to_string())
# This tells me min, max, mean, std for each column.
# If one feature has a very different scale than others, I'll need to scale later.


#
# STEP 3: SEPARATE FEATURES (X) AND TARGET (y)

# In supervised learning, every sample has:
#   X = the INPUT  - the measurements the model is allowed to see
#   y = the OUTPUT - the correct answer I want the model to learn to predict
#
# Analogy: X is like the question paper, y is like the answer key.
# The model studies the relationship between X and y during training.

X = iris.data    # shape: (150, 4) → 150 flowers, 4 measurements each
y = iris.target  # shape: (150,)   → 150 labels (0, 1, or 2)

print("\n\nSTEP 3: Features and Target Separated")
print(f"   X (features) shape : {X.shape}  → 150 samples with 4 features each")
print(f"   y (labels)   shape : {y.shape}  → 150 correct answers")
print(f"   Unique labels in y : {np.unique(y)}  → 0=Setosa, 1=Versicolor, 2=Virginica")


# 
# STEP 4: FEATURE SCALING
# 
# This step confused me at first, but here's how I understood it:
#
# The KNN algorithm works by measuring the DISTANCE between data points.
# Imagine feature A has values ranging from 0 to 8 (sepal length in cm),
# and feature B has values ranging from 0 to 1000 (hypothetically).
# When KNN calculates distance, feature B would completely DOMINATE
# just because its numbers are bigger - even if feature A is more important!
#
# StandardScaler fixes this by rescaling every feature so that:
#   - Mean  = 0
#   - Standard Deviation = 1
#
# Now all 4 features are on the same scale and contribute equally.
# This is called "normalization" or "standardization."

scaler = StandardScaler()

# fit_transform() does two things at once:
#   fit()       → calculates the mean and std of each feature
#   transform() → uses those values to rescale the data
X_scaled = scaler.fit_transform(X)

print("\n\nSTEP 4: Feature Scaling Done (StandardScaler)")
print(f"   BEFORE scaling → Column 0 mean: {X[:, 0].mean():.2f},  std: {X[:, 0].std():.2f}")
print(f"   AFTER  scaling → Column 0 mean: {X_scaled[:, 0].mean():.4f}, std: {X_scaled[:, 0].std():.4f}")
# This confirms the scaling worked correctly.


# STEP 5: SPLIT DATA INTO TRAINING AND TESTING SETS

# This is one of the most important steps in ML.
# I cannot train and test on the same data - that would be like
# giving a student the exam paper to memorize, then testing them
# on the exact same paper. They'd score 100% but learn nothing!
#
# The standard approach:
#   80% of data → Training set  (the model LEARNS from this)
#   20% of data → Test set      (locked away, used only for final evaluation)
#
# Parameters I used:
#   test_size=0.2    → 20% goes to testing, 80% to training
#   random_state=42  → fixes the random shuffle so results are reproducible
#   stratify=y       → makes sure each species is represented proportionally
#                      in both train and test sets (keeps the 50/50/50 balance)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n\nSTEP 5: Train-Test Split Complete")
print(f"   Training samples : {X_train.shape[0]}  (80% of 150)")
print(f"   Testing  samples : {X_test.shape[0]}   (20% of 150)")
print(f"   Train class distribution : {np.bincount(y_train)}  → [Setosa, Versicolor, Virginica]")
print(f"   Test  class distribution : {np.bincount(y_test)}   → each class has 10 samples")
# Perfect! 40 of each in train, 10 of each in test. Stratify worked!



# STEP 6: FIND THE BEST VALUE OF K

# KNN needs me to choose a value for K - the number of neighbors
# it looks at when making a decision (majority vote).
#
# But how do I choose K?
#
# K=1  - The model only looks at 1 nearest neighbor.
#         Super sensitive to noisy/wrong data points. OVERFITTING.
#
# K=100-→ Looks at 100 neighbors. Way too many. The model becomes
#          too general and ignores important local patterns. UNDERFITTING.
#
# The trick is to find the "sweet spot" - a K value where the
# error rate is lowest. I do this by testing K from 1 to 20
# and recording the error rate for each one.

print("\n\nSTEP 6: Finding the Best K Value (Testing K = 1 to 20)")
print("-" * 50)

error_rates = []  # I'll store the error rate for each K here
k_range = range(1, 21)

for k in k_range:
    # Build a temporary model with this K value
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(X_train, y_train)
    y_pred_temp = knn_temp.predict(X_test)

    # Error rate = 1 - accuracy  (how often it got it WRONG)
    error = 1 - accuracy_score(y_test, y_pred_temp)
    error_rates.append(error)

    print(f"   K = {k:2d}  |  Error Rate: {error:.4f}  |  Accuracy: {(1-error)*100:.2f}%")

# Pick the K with the lowest error rate
optimal_k = k_range[np.argmin(error_rates)]
print(f"\n   Best K found = {optimal_k}  (this gives the lowest error rate)")


# STEP 7: BUILD, TRAIN, AND PREDICT WITH THE FINAL MODEL
# Now I use the best K I found above to build my actual model.
#

# Step 7a: INSTANTIATE - Create the model
model = KNeighborsClassifier(n_neighbors=optimal_k)

# Step 7b: FIT - Train (memorize) the training data
model.fit(X_train, y_train)

# Step 7c: PREDICT - Make predictions on the test set
y_pred = model.predict(X_test)

print("\n\nSTEP 7: Model Trained and Predictions Made!")
print(f"   Algorithm Used : K-Nearest Neighbors")
print(f"   K value        : {optimal_k}")
print(f"\n   Checking first 10 predictions against actual labels:")
print(f"   {'#':<4} {'Predicted':<15} {'Actual':<15} {'Result'}")
print(f"   {'-'*45}")

class_names = ['Setosa', 'Versicolor', 'Virginica']
for i in range(10):
    result = "CORRECT" if y_pred[i] == y_test[i] else "WRONG"
    print(f"   {i+1:<4} {class_names[y_pred[i]]:<15} {class_names[y_test[i]]:<15} {result}")



# STEP 8: EVALUATE MODEL PERFORMANCE
# Now comes the honest check - how well did my model actually do?
#
# I use multiple metrics because accuracy ALONE can be misleading.
# (The slides called this the "Accuracy Mirage")
# For example: if 99% of data is class A and 1% is class B,
# a model that always guesses A has 99% accuracy but is useless.
#
# So I look at:
#
# ACCURACY      - Overall % of correct predictions
#
# CONFUSION MATRIX 
#   - TP (True Positive)  : Correctly predicted as positive
#   - TN (True Negative)  : Correctly predicted as negative
#   - FP (False Positive) : Predicted positive, actually negative (False Alarm)
#   - FN (False Negative) : Predicted negative, actually positive (Missed Detection)
#
# PRECISION - Of all predicted as class X, how many actually were X?
#             
#
# RECALL    - Of all actual class X, how many did the model find?
#             (measures sensitivity - useful for medical diagnosis)
#
# F1 SCORE  - Harmonic mean of Precision and Recall.
#             Best single number to judge a model fairly.

accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')
cm = confusion_matrix(y_test, y_pred)

print("\n\nSTEP 8: Model Evaluation Results")
print("=" * 50)
print(f"   Overall Accuracy : {accuracy * 100:.2f}%")
print(f"   Weighted F1 Score: {f1:.4f}  (1.0 = perfect, 0.0 = terrible)")
print()

# Print the confusion matrix in a readable format
print("   Confusion Matrix (Rows = Actual | Columns = Predicted):")
print(f"   {'':14} {'Setosa':>10} {'Versicolor':>12} {'Virginica':>10}")
print(f"   {'-'*48}")
for i, row in enumerate(cm):
    print(f"   {class_names[i]:<14} {row[0]:>10} {row[1]:>12} {row[2]:>10}")

# The diagonal (top-left to bottom-right) = correct predictions
# Any number OFF the diagonal = a mistake the model made
print("\n   (Numbers on the diagonal are correct predictions)")
print("   (Numbers off the diagonal are mistakes)")

print("\n   Detailed Report per Species:")
print(classification_report(y_test, y_pred, target_names=class_names))
# This shows precision, recall, f1-score for EACH species individually.




# STEP 9: VISUALIZATIONS

# I create 4 charts to visually explain what happened.
# Charts help me understand the model much better
# than just staring at numbers.
#
# Chart 1: Error Rate vs K  → shows how I found the best K
# Chart 2: Confusion Matrix  → shows where my model made mistakes
# Chart 3: Feature Scatter   → shows WHY KNN works on this dataset
# Chart 4: Test Predictions  → shows which test points were right/wrong

print("\n\nSTEP 9: Creating Visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    'Project 2: KNN Classification - Iris Dataset\nDecodeLabs Industrial Training | Batch 2026',
    fontsize=13, fontweight='bold'
)

# --- Chart 1: Error Rate vs K ---
# This is the chart that helped me decide which K to use.
# The lowest point on the curve = the best K value.
ax1 = axes[0, 0]
ax1.plot(list(k_range), error_rates, marker='o', color='steelblue',
         linewidth=2, markersize=6, label='Error Rate')
ax1.axvline(x=optimal_k, color='red', linestyle='--',
            label=f'Best K = {optimal_k}')
ax1.set_title('Error Rate vs K Value\n(I used this to find the best K)', fontweight='bold')
ax1.set_xlabel('K (Number of Neighbors)')
ax1.set_ylabel('Error Rate (lower is better)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# --- Chart 2: Confusion Matrix Heatmap ---
# Darker blue = more predictions in that cell.
# I want the diagonal to be dark (lots of correct predictions)
# and everywhere else to be light (very few mistakes).
ax2 = axes[0, 1]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names, ax=ax2,
            linewidths=0.5)
ax2.set_title('Confusion Matrix\n(Diagonal = Correct, Off-Diagonal = Mistakes)', fontweight='bold')
ax2.set_ylabel('Actual Species')
ax2.set_xlabel('Predicted Species')

# --- Chart 3: Feature Space Scatter Plot ---
# This chart plots Petal Length vs Petal Width for all 150 flowers.
# I can visually SEE why KNN works here - the 3 species form
# clearly separate clusters in this 2D space!
# Setosa is completely isolated. Versicolor and Virginica overlap slightly.
ax3 = axes[1, 0]
colors = ['#2196F3', '#FF9800', '#4CAF50']
for i, (species, color) in enumerate(zip(class_names, colors)):
    mask = y == i
    ax3.scatter(X[mask, 2], X[mask, 3],
                label=species, color=color, alpha=0.7, edgecolors='k', s=60)
ax3.set_title('Petal Length vs Petal Width\n(See how the 3 species form clusters?)', fontweight='bold')
ax3.set_xlabel('Petal Length (cm)')
ax3.set_ylabel('Petal Width (cm)')
ax3.legend(title='Species')
ax3.grid(True, alpha=0.3)

# --- Chart 4: Test Set Prediction Results ---
# This shows the 30 test flowers plotted in feature space.
# Green dot = my model predicted correctly
# Red dot   = my model got it wrong
ax4 = axes[1, 1]
correct = y_pred == y_test
colors_pred = ['#4CAF50' if c else '#F44336' for c in correct]
ax4.scatter(X_test[:, 2], X_test[:, 3],
            c=colors_pred, s=120, edgecolors='k', linewidths=0.7)
ax4.set_title(
    f'My Model\'s Test Predictions\nGreen=Correct, Red=Wrong  |  Accuracy: {accuracy*100:.1f}%',
    fontweight='bold'
)
ax4.set_xlabel('Petal Length (scaled)')
ax4.set_ylabel('Petal Width (scaled)')

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#4CAF50', edgecolor='k', label='Correct prediction'),
    Patch(facecolor='#F44336', edgecolor='k', label='Wrong prediction')
]
ax4.legend(handles=legend_elements)
ax4.grid(True, alpha=0.3)

plt.tight_layout()

# Save the chart in the same folder as this script
plt.savefig('iris_knn_results.png', dpi=150, bbox_inches='tight')
plt.close()
print("   All 4 charts saved as: iris_knn_results.png")
print("   (Check the same folder where this script is saved)")



# STEP 10: PREDICT A BRAND NEW FLOWER
# This is the coolest part for me! I can give the model
# measurements of a flower it has NEVER seen before,
# and it will tell me which species it probably belongs to.
#
#
# I'll test with 3 different flowers to make sure it works:

print("\n\nSTEP 10: Predicting New Flowers (Real-World Test)")
print("=" * 55)

# List of test flowers: [sepal_length, sepal_width, petal_length, petal_width]
test_flowers = [
    ([5.1, 3.5, 1.4, 0.2], "Probably Setosa"),
    ([6.0, 2.9, 4.5, 1.5], "Probably Versicolor"),
    ([6.7, 3.1, 5.6, 2.4], "Probably Virginica"),
]

for flower_data, hint in test_flowers:
    # I must scale the new flower using the SAME scaler I trained with
    
    new_flower = np.array([flower_data])
    new_flower_scaled = scaler.transform(new_flower)

    prediction = model.predict(new_flower_scaled)
    probabilities = model.predict_proba(new_flower_scaled)[0]

    print(f"\n   Input : sepal={flower_data[0]}, {flower_data[1]} | petal={flower_data[2]}, {flower_data[3]}")
    print(f"   Hint  : {hint}")
    print(f"   Result: My model says --> {class_names[prediction[0]]}")
    print(f"   Confidence per class:")
    for name, prob in zip(class_names, probabilities):
        bar = '#' * int(prob * 25)
        print(f"     {name:<12}: {prob*100:5.1f}%  [{bar}]")



# FINAL SUMMARY
# Let me summarize what I built and what I learned:

print("\n\n" + "=" * 60)
print("  PROJECT 2 - FINAL SUMMARY")
print("=" * 60)
print(f"  Dataset       : Iris Flower Dataset (150 samples, 3 classes)")
print(f"  Algorithm     : K-Nearest Neighbors (KNN)")
print(f"  Best K found  : {optimal_k}")
print(f"  Train/Test    : 80% training / 20% testing")
print(f"  Accuracy      : {accuracy * 100:.2f}%")
print(f"  F1 Score      : {f1:.4f}")
print()
print("  What I learned:")
print("  - How to load and explore a real dataset")
print("  - Why feature scaling matters for distance-based models")
print("  - How train/test split prevents cheating in evaluation")
print("  - How KNN classifies using majority vote among neighbors")
print("  - Why F1 score is more reliable than accuracy alone")
print("  - How to read a confusion matrix to find model weaknesses")
print()
print("  PROJECT 2 COMPLETE!")
print("=" * 60)