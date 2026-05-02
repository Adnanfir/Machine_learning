# Plotting Methods Notebook - Complete Function Notes

This README documents the important functions, methods, and classes used in `Plotting_Methods.ipynb`, in notebook order.

## 1) Data Loading and Overview

### `pd.read_csv(path)`
Reads tabular data from a CSV/text-like file into a pandas DataFrame.

### Custom `Reading_Csv()`
User-defined helper function that stores a file path and returns the loaded DataFrame.

### `DataFrame.head()`
Shows the first 5 rows by default.

### `DataFrame.describe()`
Returns summary statistics for numeric columns (count, mean, std, min, quartiles, max).

## 2) Basic Plotting with Pandas and Matplotlib

### `DataFrame.plot(kind='density', y='BMI', x='Age', ...)`
Creates a kernel-density style plot using pandas plotting wrapper.

### `Series.hist(bins=...)` and `DataFrame.hist(...)`
Plots histogram(s) to show distributions of values.

### `DataFrame.plot(kind='scatter', x=..., y=...)`
Creates a scatter plot for relationship between two features.

### `plt.figure(figsize=(w,h))`
Creates a new figure with chosen size.

### `plt.scatter(...)`
Draws a scatter plot with optional marker size/color mapping.

### `plt.xlabel()`, `plt.ylabel()`, `plt.title()`, `plt.colorbar()`, `plt.show()`
Adds labels, title, color legend, and displays plot.

## 3) Missing Value Handling and Train/Test Split

### `KNNImputer(n_neighbors=5)`
Imputes missing values using nearest neighbors in feature space.

### `DataFrame.replace(0, np.nan)`
Replaces invalid zeros with NaN so imputers can treat them as missing values.

### `DataFrame.drop('Outcome', axis=1)`
Removes target column from feature matrix.

### `train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)`
Splits data into train/test sets with class-balance preservation.

### `knn_imputer.fit_transform(train_subset)`
Learns imputation pattern from train data and returns imputed values.

### `knn_imputer.transform(test_subset)`
Applies train-learned imputation to test data (prevents data leakage).

### `isnull().sum()`
Counts missing values per column.

### `(X_train[col] == 0).sum()`
Counts zero values in a column after preprocessing checks.

### `Series.min()`
Gets minimum value in a Series.

## 4) Outlier Handling and Transformation

### `Series.quantile(q)`
Returns specified percentile (e.g., 25th and 75th percentiles for IQR).

### `Series.clip(lower, upper)`
Caps values below/above limits to lower/upper bounds.

### `np.log1p(x)`
Computes `log(1 + x)` safely, including for zero values.
Used to reduce right-skew.

### `RobustScaler()`
Scales features using median and IQR, robust against outliers.

### `scaler.fit_transform(X_train[[...]] )`
Learns robust scaling parameters and transforms train features.

### `scaler.transform(X_test[[...]] )`
Applies learned scaling to test features.

## 5) Exploratory Visual Analysis with Seaborn

### `sns.boxplot(data=..., width=...)`
Shows distribution spread and outliers.

### `sns.heatmap(corr_matrix, annot=True, fmt='.2f')`
Plots correlation matrix with optional numeric annotations.

### `sns.pairplot(df.sample(n), hue='Outcome')`
Creates pairwise scatter/hist plots for sampled rows, colored by class.

### `pd.concat([X_train, y_train], axis=1)`
Combines features and target side-by-side into one DataFrame.

### `DataFrame.corr()`
Computes pairwise correlation among numeric columns.

### `DataFrame.select_dtypes(include=['number'])`
Selects only numeric columns for correlation/analysis.

## 6) Feature Engineering

### `for df in [X_train, X_test]: ...`
Applies the same feature-engineering logic consistently to train and test sets.

### Interaction features (multiplication)
- `df['Glucose_BMI'] = df['Glucose'] * df['BMI']`
- `df['Skin_BMI'] = df['SkinThickness'] * df['BMI']`
- `df['Age_Preg'] = df['Age'] * df['Pregnancies']`
- `df['Insulin_Glucose'] = df['Insulin'] * df['Glucose']`
These capture combined effects between variables.

### `pd.cut(series, bins=..., labels=False, retbins=True)`
Bins continuous values into ordered integer groups.
`retbins=True` also returns numeric bin edges so test data can use identical boundaries.

### `fillna(0)`
Fills NaN category assignments (e.g., out-of-bin values) with fallback group.

### `list(X_train.columns)`, `print(X_train.shape)`
Quickly inspects current feature list and matrix size.

## 7) Group-Based Outcome Analysis

### `DataFrame.groupby('group_col')['Outcome'].mean()`
Computes diabetes rate per group.

### `Series.value_counts()`
Counts rows per category.

### `.plot(kind='bar')`
Visualizes grouped means/counts as bar charts.

### `scatter_matrix(train_data[attributes], figsize=...)`
Creates multi-feature scatter matrix for visual relationships.

## 8) Preprocessing Pipeline for Modeling

### `ColumnTransformer([...])`
Applies different preprocessing to different column subsets.

### `StandardScaler()`
Standardizes numeric features (mean 0, std 1).

### `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`
Converts categorical bins to one-hot vectors; ignores unseen categories at inference.

### `Pipeline([...])`
Chains preprocessing and model into one reusable estimator.

### `LogisticRegression(max_iter=2000, class_weight='balanced')`
Linear probabilistic classifier with class weighting for imbalance.

### `pipeline.fit(X_train, y_train)`
Trains preprocessing + model end-to-end.

### `pipeline.predict(X_test)`
Generates class predictions.

### `pipeline.predict_proba(X_test)[:, 1]`
Returns probability of positive class (diabetes = 1).

### `pipeline.score(X, y)`
Returns mean accuracy.

### `pipeline.named_steps['model']`
Accesses specific step object inside pipeline.

## 9) Metrics and Evaluation

### `classification_report(y_true, y_pred)`
Prints precision, recall, f1-score, and support per class.

### `confusion_matrix(y_true, y_pred)`
Counts TP/TN/FP/FN outcomes in matrix form.

### `accuracy_score(y_true, y_pred)`
Computes prediction accuracy.

### `roc_auc_score(y_true, y_prob)`
Computes ROC-AUC from true labels and predicted probabilities.

### `mean_squared_error(...)`
Regression metric import (present in notebook, not essential for binary classification here).

## 10) Coefficients and Feature Importance View

### `preprocessor.get_feature_names_out()`
Returns final transformed feature names (including one-hot columns).

### `pd.Series(model.coef_[0], index=feature_names).sort_values()`
Maps logistic coefficients to feature names and sorts them.

### `Series.plot(kind='barh', figsize=...)`
Plots horizontal feature-importance-like coefficient chart.

### `pd.DataFrame({...}).sort_values(by='Importance', key=abs, ascending=False)`
Creates ranked table by absolute coefficient magnitude.

## 11) Hyperparameter Tuning

### `GridSearchCV(estimator=..., param_grid=..., cv=5, scoring='roc_auc', n_jobs=-1)`
Exhaustive parameter search using cross-validation.

### `grid.fit(X_train, y_train)`
Runs grid search and stores best model/settings.

### `grid.best_params_`, `grid.best_score_`
Best hyperparameters and CV score.

### `grid.best_estimator_`
Returns best fitted pipeline.

## 12) Model Saving

### `joblib.dump(model, 'final_diabetes_model.pkl')`
Serializes and saves trained model to disk for reuse/deployment.

## 13) Frequently Used NumPy/Pandas Helpers

### `np.nan`
Represents missing value.

### `np.inf`, `-np.inf`
Positive/negative infinity used for open-ended bins.

### `np.random.randint(low, high, size)`
Generates random integers (used in other notebooks too; common utility).

### `DataFrame.copy()`
Creates a copy to avoid modifying original object by reference.

### `DataFrame.columns`
Lists column names.

### `Series.nsmallest(n)`
Returns smallest `n` values for quick inspection.

## 14) End-to-End Notebook Flow

Load diabetes data -> visualize distributions -> mark/repair missing values -> split train/test safely -> outlier clipping + log transforms + robust scaling -> engineer interaction and binned features -> perform EDA plots/correlations -> build preprocessing+logistic pipeline -> evaluate metrics -> tune with GridSearchCV -> inspect coefficients -> save best model.

## 15) Important Implementation Notes

- Fit transformers (`imputer`, `scaler`, bin boundaries) on train data first, then apply to test data.
- Keep train/test feature columns aligned before fitting the pipeline.
- For classification ROC-AUC, use probabilities (`predict_proba`) rather than hard labels.
- In the notebook, there is a stray token `myu` in one cell that can cause an execution error if run as-is.
