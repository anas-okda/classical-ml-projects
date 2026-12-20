import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_curve, confusion_matrix, f1_score
from imblearn.under_sampling import RandomUnderSampler
from collections import Counter
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as pipe
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier

train = pd.read_csv("D:/Machine learning course/project(2)/engineered data/train.csv",index_col=0)
val = pd.read_csv("D:/Machine learning course/project(2)/engineered data/val.csv",index_col=0)

X_train = train.iloc[:,:-1]
y_train = train.iloc[:,-1]
X_val = val.iloc[:,:-1]
y_val = val.iloc[:,-1]

''' classical sklearn.LogisticRegression'''
# model = LogisticRegression()
# model.fit(X_train,y_train)
#
# y_pred_train = model.predict(X_train)
# y_pred_val = model.predict(X_val)
#
# print('accuracy train=',accuracy_score(y_train,y_pred_train)) #accuracy train= 0.9993504213483146
# print('accuracy val=',accuracy_score(y_val,y_pred_val)) #accuracy val= 0.9993504213483146
#
# y_pred_train_prob = model.predict_proba(X_train)[:,1]
# y_pred_val_prob = model.predict_proba(X_val)[:,1]
#
# precision, recall, threshold = precision_recall_curve(y_train, y_pred_train_prob)
# precision, recall = precision[:-1], recall[:-1]
#
# f1 = 2*precision*recall/(precision+recall)
#
# best_threshold_idx = np.argmax(f1)
# best_threshold = threshold[best_threshold_idx]
# print('best threshold =',best_threshold) # best threshold = 0.21240908700417474
#
# y_pred = (y_pred_train_prob >= best_threshold).astype(int)
#
# conf = confusion_matrix(y_train, y_pred)
#
# tn, fp, fn, tp = conf.ravel()
#
#
#
# print(conf)                                         # confusion matrix :
# print(f'f1 ={np.argmax(f1)}')                       # [[56855    15]
# print(f'tn ={tn}, fp ={fp}, fn ={fn}, tp ={tp}')    #  [   21    69]]
#                                                     #
#                                                     # tn =56855, fp =15, fn =21, tp =69
#                                                     # f1 =56815
'''under sampling'''
# counter = Counter(y_train)
# print(counter) #Counter({0: 56870, 1: 90})
#
# factor, minority_size = 100, counter[1] # best factor = 100
# rus = RandomUnderSampler(sampling_strategy={0: factor * minority_size}, random_state=0)
#
# model = LogisticRegression()
#
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
#
# pipeline = pipe(steps=[('resample',rus),
#                        ('classifier',model)
#                        ]
#                 )
# y_train_pred_prob = cross_val_predict(pipeline, X_train, y_train, cv=skf, method = 'predict_proba')[:,1]
#
# precision, recall, threshold = precision_recall_curve(y_train, y_train_pred_prob)
# precision, recall = precision[:-1], recall[:-1]
#
# f1 = 2*precision*recall/(precision+recall)
#
# best_threshold_idx = np.argmax(f1)
# best_threshold = threshold[best_threshold_idx]
# print('best threshold =',best_threshold) #best threshold = 0.4818005924965781
#
# pipeline.fit(X_train, y_train)
# y_val_pred_prob = pipeline.predict_proba(X_val)[:,1]
#
# y_val_pred = (y_val_pred_prob >= best_threshold).astype(int)
#
# f1 = f1_score(y_val, y_val_pred)
# print(f'f1 score = {f1}') #f1 score = 0.7978142076502732
#
# conf = confusion_matrix(y_val, y_val_pred)
# tn, fp, fn, tp = conf.ravel()
#
# print(conf)                                       # confusion matrix :[[56850    20]
# print(f'tn ={tn}, fp ={fp}, fn ={fn}, tp ={tp}')  #                   [    17    73]]
#                                                   # tn =56850, fp =20, fn =17, tp =73

'''over sampling'''
# counter = Counter(y_train)
# print(counter) #Counter({0: 56870, 1: 90})
#
# factor, majority_size = 100, counter[0] #best factor = 100
# process = SMOTE(random_state=0, sampling_strategy={1: int(majority_size / factor)}, k_neighbors=2)
#
# model = LogisticRegression()
#
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
#
# pipeline = pipe(steps=[('resample',process),
#                        ('classifier', model)
#                       ]
#                 )
#
#
# y_train_pred_prob = cross_val_predict(pipeline, X_train, y_train, cv = skf, method = 'predict_proba')[:,1]
#
# precision, recall, threshold = precision_recall_curve(y_train, y_train_pred_prob)
# precision, recall = precision[:-1], recall[:-1]
#
# f1 = 2*precision*recall/(precision+recall)
#
# best_threshold_idx = np.argmax(f1)
# best_threshold = threshold[best_threshold_idx]
# print('best threshold =',best_threshold) # best threshold = 0.626358245550927
#
# pipeline.fit(X_train, y_train)
#
# y_val_pred_prob = pipeline.predict_proba(X_val)[:,1]
# y_val_pred = (y_val_pred_prob >= best_threshold).astype(int)
#
# f1 = f1_score(y_val, y_val_pred)
# print(f'f1 score = {f1}') # f1 score = 0.8192771084337349
#
# conf = confusion_matrix(y_val, y_val_pred)
# tn, fp, fn, tp = conf.ravel()
#
# print(conf)                                       # confusion matrix :[[56862     8]
# print(f'tn ={tn}, fp ={fp}, fn ={fn}, tp ={tp}')  #                   [    22    68]]
#                                                   # tn =56862, fp =8, fn =22, tp =68

'''Undersampling majority + Oversampling minority'''
# counter = Counter(y_train)
# print(counter) #Counter({0: 56870, 1: 90})
#
# factor_over , majority_size = 300, counter[0] #best factor_over  = 300
# factor_under, minority_size = 300, counter[1] #best factor_under = 300
# over_process = SMOTE(random_state=0, sampling_strategy={1: int(majority_size / factor_over)}, k_neighbors=2)
# under_process = RandomUnderSampler(sampling_strategy={0: factor_under * minority_size}, random_state=0)
#
# model = LogisticRegression(C=.1)
# pipeline = pipe(steps=[('over', over_process), ('under', under_process), ('classifier',model)])
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
#
# y_train_pred_prob = cross_val_predict(pipeline, X_train, y_train, cv=skf, method='predict_proba')[:,1]
#
# precision, recall, threshold = precision_recall_curve(y_train, y_train_pred_prob)
# precision, recall = precision[:-1], recall[:-1]
#
# f1 = 2*precision*recall/(precision+recall)
#
# best_threshold_idx = np.argmax(f1)
# best_threshold = threshold[best_threshold_idx]
# print('best threshold =',best_threshold) # best threshold = 0.7095563921073744
#
# pipeline.fit(X_train, y_train)
#
# y_val_pred_prob = pipeline.predict_proba(X_val)[:,1]
# y_val_pred = (y_val_pred_prob >= best_threshold).astype(int)
#
# f1 = f1_score(y_val, y_val_pred)
# print(f'f1 score = {f1}') # f1 score = 0.8214285714285714
#
# conf = confusion_matrix(y_val, y_val_pred)
# tn, fp, fn, tp = conf.ravel()
#
# print(conf)                                       # confusion matrix :[[56861     9]
# print(f'tn ={tn}, fp ={fp}, fn ={fn}, tp ={tp}')  #                   [    21    69]]
#                                                   # tn =56861, fp =9, fn =21, tp =69
#
# scores = cross_val_score(pipeline, X_train, y_train, cv=skf, scoring='f1')
# print(f"F1 Scores: {scores}") # F1 Scores: [0.72727273 0.86486486 0.70967742 0.85714286 0.72727273]
# print(f"Standard Deviation: {scores.std()}") # F1 Scores: [0.72727273 0.86486486 0.70967742 0.85714286 0.72727273]

'''Cost-Sensitive Learning'''
# cnter = Counter(y_train)
# print(cnter) #Counter({0: 56870, 1: 90})
# importance = 10
# model = LogisticRegression(solver = 'lbfgs', class_weight = {0:1,1:importance},max_iter=500) # (importance = 10) was manually selected
#
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
#
# y_train_pred_prob = cross_val_predict(model, X_train, y_train, cv=skf, method='predict_proba')[:,1]
#
# precision, recall, threshold = precision_recall_curve(y_train, y_train_pred_prob)
# precision, recall = precision[:-1], recall[:-1]
# f1 = 2*precision*recall/(precision+recall)
#
# best_threshold_idx = np.argmax(f1)
# best_threshold = threshold[best_threshold_idx]
# print('best threshold =',best_threshold) # best threshold = 0.9210692997488412
#
# model.fit(X_train, y_train)
# y_val_pred_prob = model.predict_proba(X_val)[:,1]
# y_val_pred = (y_val_pred_prob >= best_threshold).astype(int)
#
# f1 = f1_score(y_val, y_val_pred)
# print(f'f1 score = {f1}') # f1 score = 0.8
#
# conf = confusion_matrix(y_val, y_val_pred)
# tn, fp, fn, tp = conf.ravel()
#
# print(conf)                                       # confusion matrix :[[56861     9]
# print(f'tn ={tn}, fp ={fp}, fn ={fn}, tp ={tp}')  #                   [    24    66]]
#                                                   # tn =56861, fp =9, fn =24, tp =66
#
# scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
# print(f"F1 Scores: {scores}") # F1 Scores: [0.64705882 0.76923077 0.83333333 0.81081081 0.76923077]
# print(f"Standard Deviation: {scores.std()}") # Standard Deviation: 0.06435781729040531


import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import *
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, RandomizedSearchCV, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline as imbalanced_make_pipeline
from collections import Counter
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

X_train_train = pd.read_csv("D:/Machine learning course/credit card fraud detection/engineered data/X_train_train.csv",index_col=0)
y_train_train = pd.read_csv("D:/Machine learning course/credit card fraud detection/engineered data/y_train_train.csv",index_col=0)

X_val = pd.read_csv("D:/Machine learning course/credit card fraud detection/engineered data/X_val.csv",index_col=0)
y_val = pd.read_csv("D:/Machine learning course/credit card fraud detection/engineered data/y_val.csv",index_col=0)

X_train = pd.read_csv("D:/Machine learning course/credit card fraud detection/engineered data/X_train.csv",index_col=0)
y_train = pd.read_csv("D:/Machine learning course/credit card fraud detection/engineered data/y_train.csv",index_col=0)

X_test = pd.read_csv("D:/Machine learning course/credit card fraud detection/engineered data/X_test.csv",index_col=0)
y_test = pd.read_csv("D:/Machine learning course/credit card fraud detection/engineered data/y_test.csv",index_col=0)

'''Over sampling'''
# accuracy_lst = []
# precision_lst = []
# recall_lst = []
# f1_lst = []
# auc_lst = []
# threshold_lst = []
#
# sss = StratifiedKFold(n_splits=5, random_state=None, shuffle=False)
#
# model = LogisticRegression(solver='liblinear')
#
# params = {"penalty": ['l1', 'l2'], 'C': [0.001, 0.01, 0.1, 1, 10, 100, 1000]}
#
# wrapper = RandomizedSearchCV(model, params, n_iter=4, scoring = 'f1', cv=3)
#
# for train_index, test_index in sss.split(X_train_train, y_train_train):
#     my_pipeline = imbalanced_make_pipeline(SMOTE(sampling_strategy=.5, random_state=0), wrapper)
#     pip = my_pipeline.fit(X_train_train.iloc[train_index], y_train_train.iloc[train_index])
#     best_est = wrapper.best_estimator_
#
#     prob = best_est.predict_proba(X_train_train.iloc[test_index])[:,1]
#
#     precision, recall, threshold = precision_recall_curve(y_train_train.iloc[test_index], prob)
#     precision, recall = precision[:-1], recall[:-1]
#
#     f1 = 2*precision*recall/(precision+recall + 1e-10)
#
#     best_threshold_idx = np.argmax(f1)
#     best_threshold = threshold[best_threshold_idx]
#
#     predicted = (prob >= best_threshold).astype(int)
#
#     accuracy_lst.append(accuracy_score(
#         y_train_train.iloc[test_index], predicted)
#     )
#     precision_lst.append(precision_score(
#         y_train_train.iloc[test_index], predicted)
#     )
#     recall_lst.append(recall_score(
#         y_train_train.iloc[test_index], predicted)
#     )
#     f1_lst.append(f1_score(
#         y_train_train.iloc[test_index], predicted)
#     )
#     auc_lst.append(roc_auc_score(
#         y_train_train.iloc[test_index], predicted)
#     )
#     threshold_lst.append(best_threshold)
#
# print('------Cross validation Train-------')
# print("accuracy: {}".format(np.mean(accuracy_lst)))
# print("precision: {}".format(np.mean(precision_lst)))
# print("recall: {}".format(np.mean(recall_lst)))
# print("f1: {}".format(np.mean(f1_lst)))
# print("threshold : {}".format(np.mean(threshold_lst)))
#
# Threshold = np.mean(threshold_lst)
#
# y_test_pred_prob = best_est.predict_proba(X_val)[:,1]
#
# y_test_pred = (y_test_pred_prob >= Threshold).astype(int)
# print('---------Val-----------')
# print('accuracy :',accuracy_score(y_val, y_test_pred))
# print('precision :',precision_score(y_val, y_test_pred))
# print('recall score',recall_score(y_val, y_test_pred))
# print('f1 score',f1_score(y_val, y_test_pred))
# print('auc score',roc_auc_score(y_val, y_test_pred))
#
# final_wrapper = RandomizedSearchCV(model, params, n_iter=4, scoring = 'f1', cv=3)
#
# my_pipeline = imbalanced_make_pipeline(SMOTE(sampling_strategy=.5, random_state=0), final_wrapper)
# pip = my_pipeline.fit(X_train, y_train)
# best_estimator = final_wrapper.best_estimator_
# prob = best_estimator.predict_proba(X_test)[:,1]
# y_test_pred = (prob >= Threshold).astype(int)
# print('---------test-------')
# print('accuracy :',accuracy_score(y_test, y_test_pred))
# print('precision :',precision_score(y_test, y_test_pred))
# print('recall score',recall_score(y_test, y_test_pred))
# print('f1 score',f1_score(y_test, y_test_pred))
# print('auc score',roc_auc_score(y_test, y_test_pred))

'''Decision trees'''
# model = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight='balanced', random_state=0)
#
# model.fit(X_train, y_train)
# y_train_pred_prob = model.predict_proba(X_train)[:, 1]
#
# precision, recall, thresholds = precision_recall_curve(y_train, y_train_pred_prob)
# precision, recall = precision[:-1], recall[:-1]
# f1 = 2 * (precision * recall) / (precision + recall )
#
# best_threshold_idx = np.argmax(f1)
# best_threshold = thresholds[best_threshold_idx]
#
# model.fit(X_train, y_train)
#
# y_test_pred_prob = model.predict_proba(X_test)[:, 1]
# y_test_pred = (y_test_pred_prob >= best_threshold).astype(int)
#
#
# print('accuracy :',accuracy_score(y_test, y_test_pred))
# print('precision :',precision_score(y_test, y_test_pred))
# print('recall score',recall_score(y_test, y_test_pred))
# print('f1 score',f1_score(y_test, y_test_pred))
# print('auc score',roc_auc_score(y_test, y_test_pred))
#
# conf = confusion_matrix(y_test, y_test_pred)
# print('confusion matrix',conf)
# tn, fp, fn, tp = conf.ravel()
# print(f"\nTN={tn}, FP={fp}, FN={fn}, TP={tp}")

'''XGBoost Boosting Classifier'''
model = XGBClassifier(
    n_estimators=200,
    max_depth=4,             # Dropping depth slightly to force broader rules
    learning_rate=0.05,
    scale_pos_weight=40,     # Lower than 100/550, but higher than 10
    colsample_bytree=0.6,    # Feature diversity
    reg_lambda=5,            # Moderate regularization
    min_child_weight=5,      # Prevents "spike" rules
    random_state=0
)

model.fit(X_train_train, y_train_train)
y_val_pred_prob = model.predict_proba(X_val)[:, 1]

precisions, recalls, thresholds = precision_recall_curve(y_val, y_val_pred_prob)

# 3. Calculate F1-Score for every threshold
# Note: F1 = 2 * (P * R) / (P + R). We handle the zero division case.
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)

# 4. Find the optimal threshold
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]
best_f1 = f1_scores[best_idx]

# 5. Plotting
plt.figure(figsize=(8, 6))
plt.plot(recalls, precisions, label='Precision-Recall Curve', color='teal', lw=2)
plt.scatter(recalls[best_idx], precisions[best_idx], color='red', marker='o',
            label=f'Best F1: {best_f1:.4f}\nThreshold: {best_threshold:.4f}')

plt.title('Precision-Recall Curve (Optimizing for F1)')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.show()


results_f1 = []
results_threshold = []
for threshold in np.arange(0.1, 0.95, 0.01):
    y_val_pred = (y_val_pred_prob >= threshold).astype(int)

    prec = precision_score(y_val, y_val_pred, zero_division=0)
    rec = recall_score(y_val, y_val_pred)
    f1 = f1_score(y_val, y_val_pred)

    results_f1.append(f1)
    results_threshold.append(threshold)


best_f1 = np.argmax(results_f1)
best_threshold = results_threshold[best_f1]

plt.figure(figsize=(8, 4))
plt.plot(results_threshold, results_f1, label='Val F1 Score')
plt.axvline(best_threshold, color='r', linestyle='--', label=f'Best Threshold: {best_threshold:.2f}')
plt.title('F1 Score vs. Threshold (Look for a Plateau!)')
plt.xlabel('Threshold')
plt.ylabel('F1 Score')
plt.legend()
plt.show()

y_test_pred_prob = model.predict_proba(X_test)[:, 1]
y_test_pred_final = (y_test_pred_prob >= best_threshold).astype(int)

print(f'Accuracy   : {accuracy_score(y_test, y_test_pred_final):.6f}')
print(f'Precision  : {precision_score(y_test, y_test_pred_final):.6f}')
print(f'Recall     : {recall_score(y_test, y_test_pred_final):.6f}')
print(f'F1-Score   : {f1_score(y_test, y_test_pred_final):.6f}')
print(f'AUC Score  : {roc_auc_score(y_test, y_test_pred_prob):.6f}')

conf = confusion_matrix(y_test, y_test_pred_final)
print(f'\nConfusion Matrix:\n{conf}')

tn, fp, fn, tp = conf.ravel()
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

'''voting'''
# model1 = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight='balanced', random_state=0)
# model2 = LogisticRegression(solver = 'lbfgs', class_weight = {0:1,1:10},max_iter=500) # (importance = 10) was manually selected
#
# voting_model = VotingClassifier(estimators=[('randomforest',model1),
#                                             ('logistic',model2)
#                                             ],
#                                 voting = 'soft',
#                                 weights = [2, 1.5]
#                                 )
#
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
#
# y_train_pred_prob = cross_val_predict(voting_model, X_train, y_train, cv=skf, method='predict_proba')[:, 1]
#
# precision, recall, thresholds = precision_recall_curve(y_train, y_train_pred_prob)
# f1 = 2 * (precision * recall) / (precision + recall)
#
# best_threshold_idx = np.argmax(f1)
# best_threshold = thresholds[best_threshold_idx]
#
# voting_model.fit(X_train, y_train)
#
# y_val_pred_prob = voting_model.predict_proba(X_val)[:, 1]
# y_val_pred = (y_val_pred_prob >= best_threshold).astype(int)
#
# val_f1 = f1_score(y_val, y_val_pred)
# conf = confusion_matrix(y_val, y_val_pred)
#
# print('f1',val_f1)
# print('confusion matrix',conf)
#
#
# tn, fp, fn, tp = conf.ravel()
# print(f"\nTN={tn}, FP={fp}, FN={fn}, TP={tp}")
#
# scores = cross_val_score(voting_model, X_train, y_train, cv=5, scoring='f1')
# print(f"F1 Scores: {scores}") # F1 Scores: [0.64705882 0.76923077 0.83333333 0.81081081 0.76923077]
# print(f"Standard Deviation: {scores.std()}") # Standard Deviation: 0.06435781729040531

