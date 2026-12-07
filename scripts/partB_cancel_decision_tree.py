
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier

from src.cancel_preprocessing import make_cancel_preprocessor

from sklearn.tree import export_text


# --------------------------------------------------
# 1. Load training and test datasets
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
test = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")

TARGET = "cancelled"

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET].astype(int)

X_test = test.drop(columns=[TARGET])
y_test = test[TARGET].astype(int)


# --------------------------------------------------
# 2. Calculate restaurant frequency from training only
# --------------------------------------------------

freq_counts = train["restaurant_id"].astype(str).value_counts().to_dict()


# --------------------------------------------------
# 3. Create full one-hot preprocessing
# --------------------------------------------------

preprocessor = make_cancel_preprocessor(
    freq_counts=freq_counts,
    drop_first=False
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)


# --------------------------------------------------
# 4. Train unrestricted Gini Decision Tree
# --------------------------------------------------

unrestricted_tree = DecisionTreeClassifier(
    criterion="gini",
    random_state=42
)

unrestricted_tree.fit(X_train_processed, y_train)

train_prob_unrestricted = unrestricted_tree.predict_proba(
    X_train_processed
)[:, 1]

test_prob_unrestricted = unrestricted_tree.predict_proba(
    X_test_processed
)[:, 1]

train_pr_auc_unrestricted = average_precision_score(
    y_train,
    train_prob_unrestricted
)

test_pr_auc_unrestricted = average_precision_score(
    y_test,
    test_prob_unrestricted
)


# --------------------------------------------------
# 5. Print initial results
# --------------------------------------------------

print("\nUNRESTRICTED GINI DECISION TREE")
print("--------------------------------")
print("Training PR-AUC:", round(train_pr_auc_unrestricted, 4))
print("Test PR-AUC:", round(test_pr_auc_unrestricted, 4))
print("Tree depth:", unrestricted_tree.get_depth())
print("Number of leaves:", unrestricted_tree.get_n_leaves())


# --------------------------------------------------
# 6. Train a pruned Gini Decision Tree
# --------------------------------------------------

pruned_tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    min_samples_leaf=20,
    random_state=42
)

pruned_tree.fit(X_train_processed, y_train)

train_prob_pruned = pruned_tree.predict_proba(
    X_train_processed
)[:, 1]

test_prob_pruned = pruned_tree.predict_proba(
    X_test_processed
)[:, 1]

train_pr_auc_pruned = average_precision_score(
    y_train,
    train_prob_pruned
)

test_pr_auc_pruned = average_precision_score(
    y_test,
    test_prob_pruned
)


# --------------------------------------------------
# 7. Compare unrestricted and pruned trees
# --------------------------------------------------

unrestricted_gap = (
    train_pr_auc_unrestricted - test_pr_auc_unrestricted
)

pruned_gap = (
    train_pr_auc_pruned - test_pr_auc_pruned
)

print("\nPRUNED GINI DECISION TREE")
print("-------------------------")
print("Training PR-AUC:", round(train_pr_auc_pruned, 4))
print("Test PR-AUC:", round(test_pr_auc_pruned, 4))
print("Tree depth:", pruned_tree.get_depth())
print("Number of leaves:", pruned_tree.get_n_leaves())

print("\nOVERFITTING COMPARISON")
print("---------------------")
print("Unrestricted train-test gap:", round(unrestricted_gap, 4))
print("Pruned train-test gap:", round(pruned_gap, 4))
print(
    "Gap reduction:",
    round(unrestricted_gap - pruned_gap, 4)
)


# --------------------------------------------------
# 8. Manually calculate and verify root Gini impurity
# --------------------------------------------------

class_counts = y_train.value_counts().sort_index()

p0 = class_counts.loc[0] / len(y_train)
p1 = class_counts.loc[1] / len(y_train)

manual_gini = 1 - (p0 ** 2 + p1 ** 2)

sklearn_gini = unrestricted_tree.tree_.impurity[0]

print("\nROOT NODE GINI IMPURITY")
print("----------------------")
print("Class 0 proportion:", round(p0, 6))
print("Class 1 proportion:", round(p1, 6))
print("Manual Gini:", manual_gini)
print("Scikit-learn Gini:", sklearn_gini)
print("Absolute difference:", abs(manual_gini - sklearn_gini))

assert abs(manual_gini - sklearn_gini) < 1e-9, (
    "Manual Gini does not match scikit-learn."
)

print("Gini verification: PASSED")



# --------------------------------------------------
# 9. Export pruned decision tree rules
# --------------------------------------------------

feature_names = preprocessor[-1].get_feature_names_out()

tree_rules = export_text(
    pruned_tree,
    feature_names=list(feature_names),
    max_depth=4,
    decimals=3
)

print("\nPRUNED DECISION TREE RULES (MAX DEPTH 4)")
print("---------------------------------------")
print(tree_rules)

# Save rules for inclusion in the Task 13 report.
rules_path = PROJECT_ROOT / "reports" / "partB_cancel_tree_rules.txt"

rules_path.write_text(
    tree_rules,
    encoding="utf-8"
)

print("\nRules saved to:", rules_path)
