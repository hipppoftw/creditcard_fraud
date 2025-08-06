from statistics import LinearRegression

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
#data from kaggle
data = pd.read_csv('creditcard.csv')


"""
Split data into training and testing
x - all data withtout Class column(fraud/not fraud) because we need to be predict if it s a fraud so that column becomes y because that is what i want to predict
"""
x = data.drop('Class', axis=1)
y = data['Class']

x_train,x_test, y_train,y_test = train_test_split(x,y, train_size=0.8, random_state=42)

#all features contribute equaly. Without it, larger numbers have more importance
scale = StandardScaler()
x_train = scale.fit_transform(x_train)
x_test = scale.transform(x_test)

#default limit 100
model = LogisticRegression(max_iter=3000)

model.fit(x_train, y_train)


y_pred = model.predict(x_test)

report = classification_report(y_test,y_pred)
print(report)