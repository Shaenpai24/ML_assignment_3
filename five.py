import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_score, recall_score, f1_score

import pandas as pd
import matplotlib.pyplot as plt
#Own kNN Classifier
def euc(x1, x2):
    return np.sqrt(np.sum((x1 -x2)**2))
def knn_predict(X_train, y_train, x_test, k):
    distances = []
    for i in range(len(X_train)):
        d = euc(X_train[i], x_test)
        distances.append((d, y_train[i]))
    distances.sort(key = lambda x: x[0])

    k_nearest = distances[:k]

    labels = [label for _, label in k_nearest]

    return max(set(labels), key=labels.count)
def knn_classifier(X_train,y_train, X_test, k):
    predictions = []
    for x in X_test:
        predictions.append(knn_predict(X_train,y_train,x, k))
    return predictions
def accuracy(y_true, y_pred):
    return np.mean(y_true==y_pred)
def confusion_matrix_own(y_true,y_pred):
    classes = np.unique(np.concatenate((y_true, y_pred)))
    n = len(classes)
    class_to_index = {label: idx for idx, label in enumerate(classes)}
    cm = np.zeros((n,n),dtype = int)

    for true, pred in zip(y_true, y_pred):
        i = class_to_index[true]
        j = class_to_index[pred]
        cm[i, j] += 1
    return cm, classes
def precision_recall_fbeta(cm, beta=1):
    precisions = []
    recalls = []
    fbetas = []

    for i in range(len(cm)):
        TP = cm[i, i]
        FP = np.sum(cm[:, i]) - TP
        FN = np.sum(cm[i, :]) - TP

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0

        if precision + recall == 0:
            fbeta = 0
        else:
            fbeta = (1 + beta**2) * precision * recall / \
                    (beta**2 * precision + recall)

        precisions.append(precision)
        recalls.append(recall)
        fbetas.append(fbeta)

    return precisions, recalls, fbetas

df = pd.read_csv("data.csv")
df["class"] = df["filename"].str.extract(r"(\d{3})")
X = df[[col for col in df.columns if col.startswith("MFCC_")]]
y = df["class"]
y = y.astype(int)
X_train, X_test,y_train,y_test = train_test_split(X,y, test_size = 0.2, random_state = 42)
neigh = KNeighborsClassifier(n_neighbors = 3)
neigh.fit(X_train,y_train)
print(neigh.score(X_test,y_test))
print(neigh.predict(X_test))
y_pred_own = knn_classifier(X_train.values, y_train.values, X_test.values, 3)
print(f"Own kNN accuracy: {accuracy(y_test.values,y_pred_own)}")
k_values = []
accuracies = []
for i in range(1, 12):
    y_pred_own = knn_classifier(X_train.values, y_train.values, X_test.values, i)
    acc = accuracy(y_test.values,y_pred_own)
    print(f"Own kNN accuracy for k = {i} : {acc}",end="\n\n")

    k_values.append(i)
    accuracies.append(acc)
cm = confusion_matrix(y_test.values,y_pred_own)
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
precision = precision_score(y_test.values, y_pred_own, average='macro')
recall = recall_score(y_test.values, y_pred_own, average='macro')
f1 = f1_score(y_test.values, y_pred_own, average='macro')
cm_own, class_labels = confusion_matrix_own(
    y_test.values,
    y_pred_own
)

print(cm_own)
# Matrix Inversion
classes = np.unique(y_train)
class_to_idx = {c: i for i, c in enumerate(classes)}

Y_train = np.zeros((len(y_train), len(classes)))
for i, label in enumerate(y_train):
    Y_train[i, class_to_idx[label]] = 1
Xtr = X_train.values
W = np.linalg.pinv(Xtr.T @ Xtr) @ Xtr.T @ Y_train
scores = X_test.values @ W
y_pred_mi = classes[np.argmax(scores, axis=1)]
precision_mi = precision_score(
    y_test.values,
    y_pred_mi,
    average='macro'
)

print("Matrix Inversion Precision (macro):", precision_mi)


print("Precision (macro):", precision)
print("Recall (macro):", recall)
print("F1-score (macro):", f1)
precisions, recalls, fbetas = precision_recall_fbeta(cm_own, beta=1)

macro_precision = np.mean(precisions)
macro_recall = np.mean(recalls)
macro_f1 = np.mean(fbetas)

print("Macro Precision:", macro_precision)
print("Macro Recall:", macro_recall)
print("Macro F1-score:", macro_f1)

axes[0].plot(k_values, accuracies, marker='*')
axes[0].set_xlabel("k (Number of Neighbours)")
axes[0].set_ylabel("Accuracy")
axes[0].set_title("Accuracy vs k for Own kNN")
axes[0].grid(True)
im = axes[1].imshow(cm, interpolation='nearest', cmap='Blues')
axes[1].set_title("Confusion Matrix (Own kNN)")
axes[1].set_xlabel("Predicted Label")
axes[1].set_ylabel("True Label")
fig.colorbar(im, ax=axes[1])
im = axes[2].imshow(cm, interpolation='nearest', cmap = 'Reds')
axes[2].set_title("Own Confusion Matrix (Own kNN)")
axes[2].set_xlabel("Predicted Label")
axes[2].set_ylabel("True Label")
fig.colorbar(im, ax=axes[2])

plt.tight_layout()
plt.show()
