# Classification Model MNIST - Complete Notes

This file explains the key functions, classes, and methods used in `classification_model_mnist.ipynb`, from beginning to end.

## 1) Data Loading and Inspection

### `fetch_openml('mnist_784', version=1)`
Downloads and loads the MNIST dataset from OpenML.
Returns a dataset object with data and target labels.

### `mnist.keys()`
Lists available fields in the dataset object.

### `X.shape`, `y.shape`
Returns dimensions of features and labels.

### `astype(np.uint8)`
Converts labels to unsigned integer type for numeric processing.

### `iloc[...]`
Selects rows by integer position.
Used to split train and test sets.

## 2) Basic Image Visualization

### `reshape(28, 28)`
Converts a flattened image vector into a 2D 28x28 image.

### `plt.imshow(image, cmap='binary')`
Displays an image matrix.

### `plt.axis('off')`
Hides axis ticks and frame.

### `plt.show()`
Renders current figure to output.

## 3) Binary Target Creation (Digit 5 vs Not 5)

### `(y_train == 5)`, `(y_test == 5)`
Creates boolean label vectors for binary classification.

## 4) SGD Classifier

### `SGDClassifier(random_state=42)`
Creates a linear classifier trained with stochastic gradient descent.

### `fit(X, y)`
Trains the model on data.

### `predict(X)`
Predicts class labels.

## 5) Manual Cross-Validation

### `StratifiedKFold(n_splits=3)`
Creates stratified folds preserving class ratio in each split.

### `split(X, y)`
Yields train/test index pairs for each fold.

### `clone(model)`
Creates a fresh copy of an estimator with the same hyperparameters.

### `sum(y_pred == y_true)`
Counts correct predictions in a fold.

### `len(y_pred)`
Returns number of predictions in that fold.

## 6) Built-in Cross Validation

### `cross_val_score(model, X, y, cv=3, scoring='accuracy')`
Runs k-fold validation and returns score per fold.

### `BaseEstimator`
Base class from scikit-learn used to define custom estimators.

### `NeverClassifier.fit()` and `NeverClassifier.predict()`
Custom baseline classifier.
Always predicts `False` to show why accuracy can be misleading on imbalanced data.

### `np.zeros(len(X), dtype=bool)`
Creates all-false predictions for baseline model.

## 7) Confusion Matrix, Precision, Recall, F1

### `cross_val_predict(model, X, y, cv=3)`
Returns out-of-fold predictions for every training sample.

### `confusion_matrix(y_true, y_pred)`
Builds confusion matrix with true positives/negatives and errors.

### `precision_score(y_true, y_pred)`
Precision: out of predicted positives, how many are correct.

### `recall_score(y_true, y_pred)`
Recall: out of actual positives, how many were found.

### `f1_score(y_true, y_pred)`
Harmonic mean of precision and recall.

## 8) Decision Scores and Threshold Tuning

### `decision_function(X)`
Returns raw confidence scores (not probabilities) for linear classifiers.

### `(y_score > threshold)`
Converts scores to boolean predictions with a chosen threshold.

### `cross_val_predict(..., method='decision_function')`
Gets out-of-fold decision scores for all samples.

### `precision_recall_curve(y_true, y_score)`
Computes precision and recall values over multiple thresholds.

### Custom: `plot_precision_recall_vs_threshold(precision, recalls, threshold)`
Plots precision and recall as threshold changes.

### `np.argmax(condition)`
Returns index of first `True` value.
Used here to find threshold where precision reaches at least 90%.

## 9) ROC and AUC

### `roc_curve(y_true, y_score)`
Computes false positive rate and true positive rate over thresholds.

### Custom: `plot_roc_curve(fpr, tpr, label=None)`
Plots ROC curve and random baseline diagonal.

### `roc_auc_score(y_true, y_score)`
Computes Area Under ROC Curve.
Higher AUC means better class ranking.

## 10) Random Forest Comparison

### `RandomForestClassifier(random_state=42)`
Ensemble model built from many decision trees.

### `cross_val_predict(..., method='predict_proba')`
Gets out-of-fold class probabilities.

### `y_probas_forest[:, 1]`
Selects probability of positive class.

## 11) Multiclass Classification

### `SVC()`
Support Vector Classifier.
By default, scikit-learn handles multiclass internally.

### `decision_function(X)`
Returns one score per class in multiclass setup.

### `np.argmax(scores)`
Returns class index with highest decision score.

### `classes_`
Stores class labels known by fitted classifier.

### `OneVsRestClassifier(SVC())`
Wraps binary estimators in one-vs-rest strategy for multiclass.

### `len(ovr_clf.estimators_)`
Number of binary classifiers trained in OVR setup.

## 12) Feature Scaling

### `StandardScaler()`
Standardizes features to zero mean and unit variance.

### `fit_transform(X)`
Learns scaling parameters and transforms input features.

## 13) Error Analysis with Confusion Matrix

### `plt.matshow(matrix, cmap=plt.cm.gray)`
Displays matrix as image heatmap.

### `conf_mx.sum(axis=1, keepdims=True)`
Sums each row (class totals).

### `norm_conf_mx = conf_mx / row_sum`
Normalizes confusion matrix by class frequency.

### `np.fill_diagonal(norm_conf_mx, 0)`
Sets diagonal to zero to highlight mistakes only.

### Boolean masking with pandas
Examples like `(y_train == cl_a) & (y_train_predict == cl_b)` filter specific error groups.

### `plt.subplot(...)`
Creates grid positions for multiple plots in one figure.

### `plot_digits(...)`
User-defined/helper function to display multiple digit images.

## 14) Multilabel Classification

### `(y_train >= 7)`, `(y_train % 2 == 1)`
Creates separate boolean targets (large digit, odd digit).

### `np.c_[a, b]`
Column-wise concatenation to build multilabel target matrix.

### `KNeighborsClassifier()`
Instance-based classifier used here for multilabel prediction.

### `f1_score(..., average='macro')`
Computes unweighted mean F1 across labels.

## 15) Multioutput Classification (Denoising)

### `np.random.randint(0, 100, size)`
Generates random integer noise.

### `x_train_mod = x_train + noise`, `x_test_mod = X_test + noise`
Adds noise to images to create noisy input samples.

### `copy()`
Creates copies of clean labels for denoising target.

### `knn_clf.fit(x_train_mod, y_train_mod)`
Trains model to map noisy images to clean images.

### `knn_clf.predict(x_test_mod[...])`
Predicts cleaned image from noisy input.

### `plot_digit(clean_digit)`
User-defined/helper display function for a single digit image.

## 16) Quick Note on Important Variables

- `some_digit`: one sample image vector used for quick checks.
- `y_train_5`, `y_test_5`: binary labels for digit 5.
- `y_score`: confidence scores from SGD.
- `threshold_90_precision`: score threshold targeting around 90% precision.
- `fpr`, `tpr`: false/true positive rates for ROC.
- `conf_mx`, `norm_conf_mx`: raw and normalized confusion matrices.

## 17) End-to-End Flow

Load MNIST -> visualize sample -> build binary 5-detector -> validate with cross-validation -> evaluate using confusion matrix/precision/recall/F1 -> tune threshold -> analyze ROC/AUC -> compare with Random Forest -> move to multiclass -> improve with scaling -> analyze errors -> extend to multilabel and multioutput denoising.
