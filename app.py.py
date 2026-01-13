#!/usr/bin/env python
# coding: utf-8

import streamlit as st



#Assignment_08:-------------------------------------------LOGISTIC REGRESSION-------------------------------------------------------




import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt





from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix
)
import joblib 





df = pd.read_csv("8. diabetes (1).csv")





print(df.info())





print(df.describe())





print(df.isnull().sum())





print(df.columns)







sns.histplot(df['Age'], kde=True, color='skyblue')
plt.title('Age Distribution')
plt.show()




sns.boxplot(x='Outcome', y='Age', data=df)
plt.title('Boxplot of Age vs Outcome')
plt.show()




sns.pairplot(df[['Glucose', 'BMI', 'Age', 'Outcome']], hue='Outcome')
plt.show()



sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()




# Step 2: Data Preprocessing




df.fillna(df.median(), inplace=True)





X = df.drop('Outcome', axis=1)
Y = df['Outcome']


df_cont = df.iloc[:,0:4]



from sklearn.preprocessing import StandardScaler
SS = StandardScaler()
SS_X = SS.fit_transform(df_cont)
SS_X = pd.DataFrame(SS_X)
SS_X.columns = list(df_cont)
SS_X.head()





from sklearn.linear_model import LogisticRegression
model = LogisticRegression()

model.fit(X,Y)





Y_pred = model.predict(X)
Y_pred





model.predict_proba(X)





y_pred_prob = model.predict_proba(X)[:,1:]





from sklearn.metrics import confusion_matrix, accuracy_score, log_loss
cm = confusion_matrix(Y,Y_pred)





print("confusion matrix:\n", cm)





score = accuracy_score(Y,Y_pred)
print("Accuracy score: ", score)





import numpy as np
from sklearn.metrics import recall_score, precision_score, f1_score

r_score = recall_score(Y,Y_pred)
print("sensitivity score: ", np.round(r_score,2))

s_score = recall_score(Y_pred,Y)
print("specificity score: ", np.round(s_score,2))

p_score = precision_score(Y,Y_pred)
print("precision score: ", np.round(p_score,2))

f1score = f1_score(Y,Y_pred)
print("f1 score: ", np.round(f1score,2))





y_pred_prob = model.predict_proba(X)[:,1:]





import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score

TPR,FPR, dummy = roc_curve(Y,y_pred_prob)

Auc = roc_auc_score(Y,y_pred_prob)
print("Area under curve score: ", np.round(Auc,2))



import matplotlib.pyplot as plt
plt.scatter(TPR,FPR)
plt.plot(TPR,FPR,color='red')
plt.xlabel("True postive rate")
plt.ylabel("False postive rate")
plt.title('RUC Curve')
plt.show()




# ROC Curve
fpr, tpr, _ = roc_curve(Y,y_pred_prob)
plt.plot(fpr, tpr, label='Logistic Regression')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()



# Step 5: Interpretation
coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_[0]
})

coefficients.sort_values(by='Coefficient', ascending=False)








# Interview Questions:
# 1. What is the difference between precision and recall?
#     Precision
#     1. Measures how accurate positive predictions are
#     2. Indicates the reliability of positive class predictions
#     3. Penalizes false positives
#     4. High precision means very few negative cases are wrongly classified as positive
#     5. Useful when the cost of false positives is high
# Precision = TP / TP + FP
#     Recall
#     1. Measures how many actual positive cases are correctly identified
#     2. Indicates the model’s ability to capture all positives
#     3. Penalizes false negatives
#     4. High recall means very few positive cases are missed
#     5. Useful when the cost of false negatives is high
# Recall = TP / TP + FN

# Precision vs Recall:
# 1. Precision focuses on prediction correctness
# 2. Recall focuses on prediction completeness
# 3. Increasing precision may decrease recall and vice versa
# 4. Often balanced using F1-score

# 2. What is cross-validation, and why is it important in binary classification?
# Cross-validation is a model evaluation technique in which the dataset is divided into k equal subsets (folds). 
# The model is trained on k−1 folds and tested on the remaining single fold. This process is repeated k times, with each fold used as the test set exactly once. 
# The final performance is calculated as the average of all k results, providing a more reliable and unbiased estimate of model performance than a single train–test split, especially in binary classification problems.

