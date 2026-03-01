import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.naive_bayes import *
from sklearn.preprocessing import *
from sklearn.metrics import *
from sklearn.model_selection import *
df=pd.read_csv("Social_Network_Ads.csv")
print(df.head())
print(df.describe())
print(df.isnull().sum())
print(df.duplicated().sum())

df.drop(columns=["User ID"],inplace=True)
print(df.head())
plt.figure(figsize=(8,6))
df['Gender']=df["Gender"].map({'Male':1,'Female':0})
mat=df.corr().round(2)
sns.heatmap(data=mat,annot=True)
plt.savefig("haha.jpg")
plt.show()
feature=["Age","EstimatedSalary"]
DF=pd.DataFrame(data=df[feature],columns=feature)
x=DF
y=df['Purchases']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.25,random_state=True)
print(x_train.shape)
print(x_test.shape)
print(y_test.shape)
print(y_train.shape)
sc=StandardScaler()
x_train=sc.fit_transform(x_train)
model=GaussianNB()
model.fit(x_train,y_train)
predict=model.predict(y_train)
acc=accuracy_score(y_train,predict)
f1=f1_score(y_train,predict)
print(f"accuracy of model : {acc}")
print(f"IQ of model {f1}")