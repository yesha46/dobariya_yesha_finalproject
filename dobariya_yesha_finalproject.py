import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split

from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.metrics import brier_score_loss
from sklearn.metrics import auc

from keras.models import Sequential
from keras.layers import Dense
from keras.layers import LSTM

heart = pd.read_csv('heart.csv')
heart.describe()

heart.info()

def fix_missing_vals(df):
    target_cols = ['RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']

    for col in target_cols:
        df[col] = df[col].replace(0, np.nan)
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
    return df
heart = fix_missing_vals(heart)

heart.head()

features = heart.iloc[:, :-1]
labels = heart.iloc[:, -1]

plt.figure(figsize=(6, 4))
sns.countplot(x='HeartDisease', data=heart)
plt.title("Heart Disease Class Distribution")
plt.xlabel("HeartDisease")
plt.ylabel("Frequency")
plt.show()

label_summary = labels.value_counts().sort_index()
count_0 = label_summary[0]
count_1 = label_summary[1]
total_obs = len(labels)

print("=== Class Imbalance Report ===")
print(f"Count of Class 0: {count_0}  |  {(count_0/total_obs)*100:.2f}%")
print(f"Count of Class 1: {count_1}  |  {(count_1/total_obs)*100:.2f}%\n")

num_cols = features.select_dtypes(include=np.number)
corr_matrix = num_cols.corr()

plt.figure(figsize=(9, 7))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", linewidths=0.6, cmap="coolwarm")
plt.title("Numeric Feature Correlation Heatmap", fontsize=14)
plt.show()

num_data = features.select_dtypes(include=[np.number])

plt.figure(figsize=(11, 9))
num_data.hist(
    figsize=(11, 9),
    bins=20,
    edgecolor='black'
)
plt.suptitle("Distribution Plots for Numerical Variables", fontsize=15)
plt.tight_layout()
plt.show()

sns.pairplot(heart, hue='HeartDisease')
plt.show()

features_train_all, features_test_all, labels_train_all, labels_test_all = train_test_split(
    features, labels, test_size=0.1, stratify=labels, random_state=21)

for df in [features_train_all, features_test_all, labels_train_all, labels_test_all]:
    df.reset_index(drop=True, inplace=True)

numeric_features_train = features_train_all.select_dtypes(include=np.number)
numeric_features_test = features_test_all.select_dtypes(include=np.number)

features_train_all_std = (numeric_features_train - numeric_features_train.mean()) / numeric_features_train.std()
features_test_all_std = (numeric_features_test - numeric_features_test.mean()) / numeric_features_test.std()

features_train_all_std.describe()

def calc_metrics(confusion_matrix):
    TP, FN = confusion_matrix[0][0], confusion_matrix[0][1]
    FP, TN = confusion_matrix[1][0], confusion_matrix[1][1]

    TPR = TP / (TP + FN)
    TNR = TN / (TN + FP)
    FPR = FP / (TN + FP)
    FNR = FN / (TP + FN)
    Precision = TP / (TP + FP)
    F1_measure = 2 * TP / (2 * TP + FP + FN)
    Accuracy = (TP + TN) / (TP + FP + FN + TN)
    Error_rate = (FP + FN) / (TP + FP + FN + TN)
    BACC = (TPR + TNR) / 2
    TSS = TPR - FPR
    HSS = 2 * (TP * TN - FP * FN) / ((TP + FN) * (FN + TN) + (TP + FP) * (FP + TN))

    metrics = [TP, TN, FP, FN, TPR, TNR, FPR, FNR, Precision, F1_measure, Accuracy, Error_rate, BACC, TSS, HSS]
    return metrics

def get_metrics(model, X_train, X_test, y_train, y_test, is_lstm=False):

    metrics_result = []

    if is_lstm:
        X_train_np, X_test_np = X_train.to_numpy(), X_test.to_numpy()
        y_train_np, y_test_np = y_train.to_numpy(), y_test.to_numpy()

        X_train_seq = X_train_np.reshape(-1, X_train_np.shape[1], 1)
        X_test_seq = X_test_np.reshape(-1, X_test_np.shape[1], 1)

        model.fit(X_train_seq, y_train_np, epochs=50, validation_data=(X_test_seq, y_test_np), verbose=0)
        test_scores = model.evaluate(X_test_seq, y_test_np, verbose=0)

        y_pred_prob = model.predict(X_test_seq)
        y_pred_label = (y_pred_prob > 0.5).astype(int)

        conf_matrix = confusion_matrix(y_test_np, y_pred_label, labels=[1, 0])
        brier = brier_score_loss(y_test_np, y_pred_prob)
        auc_score = roc_auc_score(y_test_np, y_pred_prob)

        metrics_result.extend(calc_metrics(conf_matrix))
        metrics_result.extend([brier, auc_score, test_scores[1]])

    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        conf_matrix = confusion_matrix(y_test, y_pred, labels=[1, 0])
        brier = brier_score_loss(y_test, y_prob)
        auc_score = roc_auc_score(y_test, y_prob)

        metrics_result.extend(calc_metrics(conf_matrix))
        metrics_result.extend([brier, auc_score, model.score(X_test, y_test)])

    return metrics_result

knn_search_space = {"n_neighbors": list(range(1, 16))}
knn_clf = KNeighborsClassifier()
knn_grid = GridSearchCV(estimator=knn_clf, param_grid=knn_search_space,
                        cv=10, n_jobs=-1, verbose=1)
knn_grid.fit(features_train_all_std, labels_train_all)

best_knn_params = knn_grid.best_params_
print("\nOptimal KNN Parameters found via GridSearchCV: ", best_knn_params)
print()

best_n_neighbors = knn_grid.best_params_['n_neighbors']
print(f"The best number of neighbors for KNN is: {best_n_neighbors}")

rf_params = {
    "n_estimators": list(range(10, 110, 10)),
    "min_samples_split": [2, 4, 6, 8, 10]
}

rf_model = RandomForestClassifier(random_state=21)
rf_grid_search = GridSearchCV(estimator=rf_model, param_grid=rf_params, cv=10, n_jobs=-1)
rf_grid_search.fit(features_train_all_std, labels_train_all)

best_rf_params = rf_grid_search.best_params_
print(f"Best parameters found for Random Forest: {best_rf_params}")

n_estimators_best = best_rf_params['n_estimators']
min_samples_split_best = best_rf_params['min_samples_split']

svc_params = {
    "kernel": ["linear"],
    "C": list(range(1, 11))
}

svc_model = SVC(probability=True, random_state=21)
svc_grid_search = GridSearchCV(estimator=svc_model, param_grid=svc_params, cv=10, n_jobs=-1)
svc_grid_search.fit(features_train_all_std, labels_train_all)

best_svc_params = svc_grid_search.best_params_
print(f"Optimal parameters for SVM: {best_svc_params}")
best_C = best_svc_params['C']

stratified_cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=21
)

metric_labels = [
    'TP', 'TN', 'FP', 'FN', 'TPR', 'TNR', 'FPR', 'FNR',
    'Precision', 'F1_measure', 'Accuracy', 'Error_rate',
    'BACC', 'TSS', 'HSS', 'Brier_score', 'AUC', 'Acc_by_package_fn'
]

knn_metrics_all, rf_metrics_all, svm_metrics_all, lstm_metrics_all = [], [], [], []
svm_C = 1.0

for fold_num, (train_idx, val_idx) in enumerate(stratified_cv.split(features_train_all_std, labels_train_all), start=1):

    X_train_fold, X_val_fold = features_train_all_std.iloc[train_idx], features_train_all_std.iloc[val_idx]
    y_train_fold, y_val_fold = labels_train_all[train_idx], labels_train_all[val_idx]

    knn_model_fold = KNeighborsClassifier(n_neighbors=best_n_neighbors)
    rf_model_fold  = RandomForestClassifier(
        n_estimators=n_estimators_best,
        min_samples_split=min_samples_split_best,
        random_state=21
    )
    svm_model_fold = SVC(C=svm_C, kernel='linear', probability=True)

    lstm_model_fold = Sequential()
    lstm_model_fold.add(LSTM(64, activation='relu', input_shape=(X_train_fold.shape[1], 1)))
    lstm_model_fold.add(Dense(1, activation='sigmoid'))
    lstm_model_fold.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

    knn_metrics_all.append(get_metrics(knn_model_fold, X_train_fold, X_val_fold, y_train_fold, y_val_fold, 0))
    rf_metrics_all.append(get_metrics(rf_model_fold, X_train_fold, X_val_fold, y_train_fold, y_val_fold, 0))
    svm_metrics_all.append(get_metrics(svm_model_fold, X_train_fold, X_val_fold, y_train_fold, y_val_fold, 0))
    lstm_metrics_all.append(get_metrics(lstm_model_fold, X_train_fold, X_val_fold, y_train_fold, y_val_fold, 1))

    fold_metrics_df = pd.DataFrame(
        [knn_metrics_all[-1], rf_metrics_all[-1], svm_metrics_all[-1], lstm_metrics_all[-1]],
        columns=metric_labels,
        index=['KNN', 'RF', 'SVM', 'LSTM']
    )

    print(f"\n=== Fold {fold_num} Metrics ===")
    print(fold_metrics_df.T.round(2))
    print("\n")

pd.set_option('display.expand_frame_repr', False)

fold_labels = [f'fold{i}' for i in range(1, 11)]

knn_metrics_df  = pd.DataFrame(knn_metrics_all, columns=metric_labels, index=fold_labels)
rf_metrics_df   = pd.DataFrame(rf_metrics_all, columns=metric_labels, index=fold_labels)
svm_metrics_df  = pd.DataFrame(svm_metrics_all, columns=metric_labels, index=fold_labels)
lstm_metrics_df = pd.DataFrame(lstm_metrics_all, columns=metric_labels, index=fold_labels)

algorithms = ['KNN', 'Random Forest', 'LTSM', 'SVM']
for alg_name, metrics_df in zip(algorithms, [knn_metrics_df, rf_metrics_df, svm_metrics_df, lstm_metrics_df]):
    print(f"\n=== Metrics for {alg_name} ===\n")
    print(metrics_df.T.round(2))
    print("\n")

metric_columns = [
    'TP', 'TN', 'FP', 'FN', 'TPR', 'TNR', 'FPR', 'FNR',
    'Precision', 'F1_measure', 'Accuracy', 'Error_rate',
    'BACC', 'TSS', 'HSS', 'Brier_score', 'AUC', 'Acc_by_package_fn'
]

knn_avg = knn_metrics_df.mean()
rf_avg  = rf_metrics_df.mean()
svm_avg = svm_metrics_df.mean()
lstm_avg = lstm_metrics_df.mean()

avg_metrics_df = pd.DataFrame({
    'KNN': knn_avg,
    'RF': rf_avg,
    'SVM': svm_avg,
    'LSTM': lstm_avg
}, index=metric_columns)

print("Average Performance Metrics for All Algorithms:\n")
print(avg_metrics_df.round(2))

knn_model = KNeighborsClassifier(n_neighbors=best_n_neighbors)
knn_model.fit(features_train_all_std, labels_train_all)

probabilities_knn = knn_model.predict_proba(features_test_all_std)[:, 1]
fpr_knn, tpr_knn, thresholds_knn = roc_curve(labels_test_all, probabilities_knn)
roc_auc_knn = auc(fpr_knn, tpr_knn)

plt.figure(figsize=(8, 8))
plt.plot(fpr_knn, tpr_knn, color='red', linewidth=2,
         label=f'KNN ROC (AUC = {roc_auc_knn:.2f})')
plt.plot([0, 1], [0, 1], color='green', linestyle='--', linewidth=2)
plt.xlim(0, 1)
plt.ylim(0, 1.05)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic - KNN')
plt.legend(loc='lower right')
plt.show()

rf_model = RandomForestClassifier(n_estimators=n_estimators_best,
                                  min_samples_split=min_samples_split_best,
                                  random_state=21)
rf_model.fit(features_train_all_std, labels_train_all)

probabilities_rf = rf_model.predict_proba(features_test_all_std)[:, 1]
fpr_rf, tpr_rf, thresholds_rf = roc_curve(labels_test_all, probabilities_rf)
roc_auc_rf = auc(fpr_rf, tpr_rf)

plt.figure(figsize=(8, 8))
plt.plot(fpr_rf, tpr_rf, color='red', linewidth=2,
         label=f'Random Forest ROC (AUC = {roc_auc_rf:.2f})')
plt.plot([0, 1], [0, 1], color='green', linestyle='--', linewidth=2)
plt.xlim(0, 1)
plt.ylim(0, 1.05)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic - Random Forest')
plt.legend(loc='lower right')
plt.show()

svm_model = SVC(C=best_C, kernel='linear', probability=True)
svm_model.fit(features_train_all_std, labels_train_all)

probabilities_svm = svm_model.predict_proba(features_test_all_std)[:, 1]
fpr_svm, tpr_svm, thresholds_svm = roc_curve(labels_test_all, probabilities_svm)
roc_auc_svm = auc(fpr_svm, tpr_svm)

plt.figure(figsize=(8, 8))
plt.plot(fpr_svm, tpr_svm, color='red', linewidth=2,
         label=f'SVM ROC (AUC = {roc_auc_svm:.2f})')
plt.plot([0, 1], [0, 1], color='green', linestyle='--', linewidth=2)
plt.xlim(0, 1)
plt.ylim(0, 1.05)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic - SVM')
plt.legend(loc='lower right')
plt.show()

lstm_model = Sequential()
lstm_model.add(LSTM(64, activation='relu', input_shape=(features_train_all_std.shape[1], 1)))
lstm_model.add(Dense(1, activation='sigmoid'))
lstm_model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

X_train_array = features_train_all_std.to_numpy().reshape(len(features_train_all_std), features_train_all_std.shape[1], 1)
X_test_array  = features_test_all_std.to_numpy().reshape(len(features_test_all_std), features_test_all_std.shape[1], 1)
y_train_array = labels_train_all.to_numpy()
y_test_array  = labels_test_all.to_numpy()

lstm_model.fit(X_train_array, y_train_array, epochs=50, validation_data=(X_test_array, y_test_array), verbose=0)
predictions_lstm = lstm_model.predict(X_test_array)
fpr_lstm, tpr_lstm, _ = roc_curve(y_test_array, predictions_lstm)
roc_auc_lstm = auc(fpr_lstm, tpr_lstm)

plt.figure(figsize=(8, 8))
plt.plot(fpr_lstm, tpr_lstm, color='red', linewidth=2, label=f'LSTM ROC (AUC = {roc_auc_lstm:.2f})')
plt.plot([0, 1], [0, 1], color='green', linestyle='--', linewidth=2)
plt.xlim(0, 1)
plt.ylim(0, 1.05)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic - LSTM')
plt.legend(loc='lower right')
plt.show()