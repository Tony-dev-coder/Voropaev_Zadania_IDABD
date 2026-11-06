import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
import matplotlib.pyplot as plt 

DATA = pd.read_csv("candy-data.csv", delimiter=',', index_col='competitorname')
train_data = DATA.drop(['Chewey Lemonhead Fruit Mix', 'Runts', 'Sixlets'])
X = pd.DataFrame(train_data.drop(['winpercent', 'Y'], axis=1))
y = pd.DataFrame(train_data['Y'])
reg = LogisticRegression(random_state=2019, solver='lbfgs').fit(X, y.values.ravel())

test_data = pd.read_csv('candy-test.csv', delimiter=',', index_col='competitorname')
X_test = pd.DataFrame(test_data.drop(['Y'], axis=1))
Y_pred = reg.predict(X_test)
Y_pred_probs = reg.predict_proba(X_test)
Y_pred_probs_class_1 = Y_pred_probs[:, 1]
Y_true = (test_data['Y'].to_frame().T).values.ravel()
fpr, tpr, _ = metrics.roc_curve(Y_true, Y_pred)
metrics.roc_auc_score(Y_true, Y_pred_probs_class_1)
metrics.recall_score(Y_true, Y_pred)
metrics.precision_score(Y_true, Y_pred)
sugar_prob = Y_pred_probs_class_1[X_test.index.get_loc('Sugar Babies')]
whoppers_prob = Y_pred_probs_class_1[X_test.index.get_loc('Whoppers')]
print(f"Вероятность Sugar Babies: {sugar_prob:.3f}")
print(f"Вероятность Whoppers: {whoppers_prob:.3f}")
print(f"Recall (TPR): {metrics.recall_score(Y_true, Y_pred):.3f}")
print(f"Precision: {metrics.precision_score(Y_true, Y_pred):.3f}")
print(f"AUC: {metrics.roc_auc_score(Y_true, Y_pred_probs_class_1):.3f}")

viz = metrics.RocCurveDisplay.from_estimator(reg, X_test, Y_true)
viz.line_.set_color('darkorange')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver operating characteristic example')
plt.legend(loc="lower right")
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.show()