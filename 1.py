import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.colors import ListedColormap
def binning(data, bin_type='equal_width', num_bins=2):
    if bin_type == 'equal_width':
        bin_edges = np.linspace(np.min(data), np.max(data), num_bins + 1)
        bin_indices = np.digitize(data, bin_edges) - 1
    elif bin_type == 'equal_frequency':
        bin_edges = np.percentile(data, np.linspace(0, 100, num_bins + 1))
        bin_indices = np.digitize(data, bin_edges) - 1
    else:
        raise ValueError("Invalid binning type. Choose either 'equal_width' or 'equal_frequency'.")
    return bin_indices, bin_edges

def width_binning(data, num_bins=2):
    bins = np.linspace(np.min(data), np.max(data), num_bins)
    bin_indices = np.digitize(data, bins) - 1
    return bin_indices, bins


def entropy(data):
    values, counts = np.unique(data, return_counts=True)
    probabilities = counts / len(data)
    return -np.sum(probabilities * np.log2(probabilities + np.finfo(float).eps)), probabilities

def gini_index(data):
    values, counts = np.unique(data, return_counts=True)
    probabilities = counts / len(data)
    return 1 - np.sum(probabilities ** 2), probabilities

def information_gain(data, feature, target):
    total_entropy = entropy(target)[0]
    feature_values = data[feature].unique()
    weighted_entropy_sum = 0
    for value in feature_values:
        subset_target = target[data[feature] == value]
        weighted_entropy_sum += (len(subset_target) / len(target)) * entropy(subset_target)[0]
    return total_entropy - weighted_entropy_sum

def best_feature(data, target):
    ig_values = {}
    for feature in data.columns:
        if feature == target.name:
            continue
        if data[feature].nunique() <= 1:
            continue
        ig = information_gain(data, feature, target)
        ig_values[feature] = ig
    if not ig_values:
        return None
    return max(ig_values, key=ig_values.get)


class DecisionTreeNode:
    def __init__(self, feature=None, value=None, children=None, is_leaf=False, prediction=None):
        self.feature = feature
        self.value = value
        self.children = children if children is not None else {}
        self.is_leaf = is_leaf
        self.prediction = prediction

def build_tree(data, target, depth=0, max_depth=None):
    if len(np.unique(target)) == 1:
        return DecisionTreeNode(is_leaf=True, prediction=target.iloc[0])
    if data.empty or (max_depth is not None and depth >= max_depth):
        majority_class = target.mode()[0]
        return DecisionTreeNode(is_leaf=True, prediction=majority_class)

    best_feat = best_feature(data, target)
    if best_feat is None:
        majority_class = target.mode()[0]
        return DecisionTreeNode(is_leaf=True, prediction=majority_class)

    node = DecisionTreeNode(feature=best_feat, is_leaf=False)

    for value in data[best_feat].unique():
        subset_data = data[data[best_feat] == value].drop(columns=[best_feat])
        subset_target = target[data[best_feat] == value]
        if subset_data.empty:
            majority_class = target.mode()[0]
            child_node = DecisionTreeNode(is_leaf=True, prediction=majority_class)
        else:
            child_node = build_tree(subset_data, subset_target, depth+1, max_depth)
        node.children[value] = child_node

    return node

def predict_tree(node, sample):
    if node.is_leaf:
        return node.prediction
    feature_value = sample.get(node.feature)
    child = node.children.get(feature_value)
    if child:
        return predict_tree(child, sample)
    else:
        return None

file_path = r"C:\Users\prana\OneDrive\Desktop\ML_lab_1\ML_LAB\audio_dataset_20250816_194332.csv"
data = pd.read_csv(file_path)

label_mapping = {"clear": 1, "unclear": 0}
data['label'] = data['label'].map(label_mapping)

data = data.drop(columns=['file_path', 'filename'], errors='ignore')

for column in data.columns:
    if np.issubdtype(data[column].dtype, np.number) and column != 'label':
        if data[column].nunique() > 4:
            data[column] = binning(data[column], bin_type='equal_width', num_bins=4)[0]


target = data['label']
features = data.drop(columns=['label'])

tree = build_tree(features, target, max_depth=5)

entropy_value, entropy_probs = entropy(target)
gini_value, gini_probs = gini_index(target)

print(f"Entropy: {entropy_value}")
print(f"Entropy Probabilities: {entropy_probs}")
print(f"Gini Index: {gini_value}")
print(f"Gini Probabilities: {gini_probs}")

print("\nDecision Tree Root Feature:", tree.feature)

sample = features.iloc[0].to_dict()
print("\nPrediction for first sample:", predict_tree(tree, sample))

class MyDecisionTree:
    def __init__(self, max_depth=None):
        self.max_depth = max_depth
        self.root = None

    def fit(self, X, y):
        self.root = build_tree(X, y, max_depth=self.max_depth)

    def predict(self, X):
        return [predict_tree(self.root, row.to_dict()) for _, row in X.iterrows()]

model = MyDecisionTree(max_depth=5)
model.fit(features, target)
predictions = model.predict(features.head())
print("Predictions for first 5 samples:", predictions)


def visualize_tree(node):
    G = nx.DiGraph()

    def add_nodes_edges(node, parent=None, edge_label=None):
        if node.is_leaf:
            node_label = f"Leaf: {node.prediction}"
        else:
            node_label = f"Feature: {node.feature}"

        G.add_node(id(node), label=node_label)

        if parent is not None:
            G.add_edge(parent, id(node), label=str(edge_label))

        for value, child in node.children.items():
            add_nodes_edges(child, id(node), edge_label=value)

    add_nodes_edges(node)

    pos = nx.spring_layout(G, seed=42)
    labels = nx.get_node_attributes(G, 'label')
    edge_labels = nx.get_edge_attributes(G, 'label')

    plt.figure(figsize=(12, 8))
    nx.draw(G, pos, labels=labels, with_labels=True, node_size=3000, node_color="lightblue", font_size=9)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)
    plt.title("Decision Tree Visualization", fontsize=14)
    plt.show()


visualize_tree(tree)


def plot_decision_boundary(model, X, y):
    
    if X.shape[1] < 2:
        X = X.copy()
        X["synthetic"] = np.random.randint(0, 4, size=len(X))

    feature_names = X.columns[:2]
    X = X[feature_names]

    x_min, x_max = X.iloc[:, 0].min() - 1, X.iloc[:, 0].max() + 1
    y_min, y_max = X.iloc[:, 1].min() - 1, X.iloc[:, 1].max() + 1

    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                         np.arange(y_min, y_max, 0.1))

    grid = pd.DataFrame(np.c_[xx.ravel(), yy.ravel()], columns=feature_names)
    Z = model.predict(grid)
    Z = np.array(Z).reshape(xx.shape)

    plt.figure(figsize=(10, 6))
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA'])
    cmap_bold = ListedColormap(['#FF0000', '#00FF00'])

    plt.contourf(xx, yy, Z, alpha=0.3, cmap=cmap_light)
    plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y, cmap=cmap_bold, edgecolor='k', s=50)
    plt.xlabel(feature_names[0])
    plt.ylabel(feature_names[1])
    plt.title("Decision Boundary of Custom Decision Tree")
    plt.show()

plot_decision_boundary(model, features, target)
