import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn import *
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.naive_bayes import BernoulliNB
from sklearn import metrics
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
df=pd.read_csv("Social_Network_Ads.csv")

print(df.sum().isnull())
df.drop(columns=["User ID"],inplace=True)
print(df.tail())
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})
print("\nGender column encoded (Male=1, Female=0).")
plt.figure(figsize=(8, 6))
#------> calculer la corrélation par paire pour toutes les colonnes
correlation_matrix = df.corr().round(2)
# annot = True pour imprimer les valeurs à l'intérieur de chaque case
sns.heatmap(data=correlation_matrix, annot=True );

#plt.show()
feature =["Age","EstimatedSalary"]
DataF=df[feature]
#----> data fragment (X-->Mat,Y-->Vecteur)
x=pd.DataFrame(data=DataF,columns=feature)
y=df["Purchased"]
#-->split  : fragmentation features and targets ----> train grp && test grp 
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.32,random_state=True)
print(x_train.shape)
print(y_train.shape)
print(x_test.shape)
print(y_test.shape)
#---> data preparation --> mise a l echelle :--<only the feature cuz res may be anything 
sc=StandardScaler()
x_train=sc.fit_transform(x_train)
x_test=sc.fit_transform(x_test)
#--->the Model 
classifier=GaussianNB() 
#train the MODEL --->ACTUALLY IS FIT IT WITH DATA SET UP!!! X&&Y TRAIN
classifier.fit(x_train,y_train)
#-->y estime par le modele
y_train_predict=classifier.predict(x_train)
#compare with real results
accuracy=accuracy_score(y_train,y_train_predict)
F1= f1_score(y_train, y_train_predict)
print("La performance du Modèle")
print("------------------------------------------------")
print("La précision est {}".format(accuracy))
print('le F1 score est {}'.format(F1))
bern=BernoulliNB()
bern.fit(x_train,y_train)
y_train_predict=bern.predict(x_train)
accuracy=accuracy_score(y_train,y_train_predict)
F1=f1_score(y_train,y_train_predict)
print("La performance du Modèle Bern")
print("------------------------------------------------")
print("La précision est {}".format(accuracy))
print('le F1 score est {}'.format(F1))