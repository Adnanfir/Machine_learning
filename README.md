# MNIST Notebook Notes (Functions Used)

This README explains the main functions and methods used in your notebook, from start to end, and what each one does.

## 1) Dataset Loading and Basic Setup

### `fetch_openml('mnist_784', version=1)`
Downloads and loads the MNIST dataset from OpenML.
It returns a dictionary-like object containing features (`data`) and labels (`target`).

### `mnist.keys()`
Shows all available keys in the loaded dataset object so you can inspect what fields are present.

### `astype(np.uint8)`
Converts label datatype to unsigned 8-bit integers.
Useful for numeric ML operations and compatibility with scikit-learn metrics.

### `iloc[...]`
Pandas indexer for selecting rows by integer position.
Used to split data into training and testing parts.

## 2) Visualization Functions

### `reshape(28, 28)`
Changes a flat 784-length image vector into a 28x28 2D image matrix.

### `plt.imshow(image, cmap='binary')`
Displays image data as a grayscale plot.

### `plt.axis('off')`
Hides axis ticks and frame for cleaner image display.

### `plt.show()`
Renders and displays the current figure.

### `plt.figure(figsize=(10, 5))`
Creates a new plotting canvas with specific width and height.

### `plt.bar(x, y, ...)`
Creates a bar chart.
Used for plotting class distribution.

### `plt.xlabel(...)`, `plt.ylabel(...)`, `plt.title(...)`, `plt.legend()`
Adds axis labels, plot title, and legend text.

### `plt.plot(...)`
Draws line plots (used for precision-recall/ROC curves).

### `plt.grid()`
Adds a grid to improve readability of line plots.

## 3) Class Distribution / Label Statistics

### `value_counts()`
Counts frequency of each unique class label in a Series.

### `sort_index()`
Sorts results by label index (0, 1, 2, ..., 9) instead of by count.

## 4) Model Creation, Training, and Prediction

### `KNeighborsClassifier()`
Creates a K-Nearest Neighbors classifier object.

### `fit(X_train, y_train)`
Trains the KNN model on input features and target labels.

### `score(X_test, y_test)`
Returns model accuracy on test data.
For classifiers, this is usually mean correct predictions.

### `predict(X)`
Predicts class labels for given input samples.

## 5) Cross Validation and Prediction Utilities

### `cross_val_score(model, X, y, cv=3, scoring='accuracy')`
Performs k-fold cross-validation and returns accuracy scores for each fold.

### `cross_val_predict(model, X, y, cv=3)`
Generates out-of-fold predictions for each training sample.
Useful for confusion matrix and metrics without evaluating on training-fit predictions.

### `cross_val_predict(model, X, y, cv=5, method='predict_proba')`
Returns class probabilities from out-of-fold predictions.
Used when probability outputs are needed for threshold or AUC-style analysis.

## 6) Evaluation Metrics

### `confusion_matrix(y_true, y_pred)`
Builds a matrix showing true vs predicted class counts.
Helps identify which digits are being confused.

### `precision_score(y_true, y_pred, average='weighted')`
Measures precision across classes using weighted averaging.
Precision answers: out of predicted positives, how many are correct.

### `recall_score(y_true, y_pred, average='weighted')`
Measures recall across classes using weighted averaging.
Recall answers: out of actual positives, how many were found.

### `f1_score(y_true, y_pred, average='weighted')`
Computes harmonic mean of precision and recall (weighted over classes).

### `precision_recall_curve(y_true, y_score)`
Computes precision and recall values for different decision thresholds.
Typically for binary classification scores.

### `roc_curve(y_true, y_score)`
Computes false positive rate and true positive rate for ROC plotting.
Usually used for binary settings unless adapted for multiclass.

### `roc_auc_score(y_true, y_score)`
Computes area under the ROC curve (AUC).
Larger value means better ranking/separation ability.

## 7) User-Defined Helper Function in Notebook

### `plot_precision_recall_vs_threshold(precision, recalls, threshold)`
Custom plotting helper defined in your notebook.
It plots precision and recall values against threshold values.

## 8) Quick Summary of Imported Modules/Objects

- `numpy as np`: numeric arrays and datatype conversion support.
- `matplotlib` / `matplotlib.pyplot as plt`: all plotting and visualization.
- `sklearn.datasets.fetch_openml`: load MNIST data.
- `sklearn.neighbors.KNeighborsClassifier`: KNN model.
- `sklearn.model_selection.cross_val_score`, `cross_val_predict`: cross-validation tools.
- `sklearn.metrics`: confusion matrix and performance metrics.

## 9) Notebook Flow in One Line

Load MNIST -> preprocess labels and split data -> inspect class balance -> train KNN -> validate with cross-validation -> evaluate with confusion matrix, precision/recall/F1, and ROC-style metrics.
# Machine_learning
