#Importing the necessary libraries
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
import os

#Reading in the file and displaying it
df = pd.read_csv("C:/Users/Abhik/Documents/Mea_culpa/ML/Iris_dataset/Iris.csv")
print(df.head())
print('\n')

#Dropping the colounm with the name 'Id'
df = df.drop(columns= ['Id'])
print(df.head())
print('\n')

#Displaying the meta-data
print(df.info())
print('\n')

#Displaying the count of unique species
print(df['Species'].value_counts())
print('\n')

#Histogram example
df['SepalLengthCm'].hist()
df['Species'].hist()
plt.show()
print('\n')

#Scatterplot
colors = ['red','orange','blue']
species = ['Iris-setosa','Iris-versicolor','Iris-virginica']
for i in range(3):
    x = df[df['Species'] == species[i]]
    plt.scatter(x['PetalLengthCm'],x['PetalWidthCm'], c = colors[i],label=species[i])
plt.xlabel("Sepal length in cm")
plt.ylabel("Sepal width in cm")
plt.title("Sepal Length vs Sepal Width by Species")
plt.legend()
plt.show()
print('\n')

#A correlation matrix, showing the observed variance
print(df.corr(numeric_only=True))
print('\n')

#Heatmap
corr = df.corr(numeric_only=True)
fig,ax = plt.subplots(figsize=(10,5))

sns.heatmap(corr,annot=True,ax=ax,cmap='coolwarm')
plt.show()
print('\n')

#Label Encoder
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

df['Species'] = le.fit_transform(df['Species'])
print(df.head())
print('\n')

#Das Model Training
from sklearn.model_selection import train_test_split
X = df.drop(columns=['Species'])
Y = df['Species']
x_train,x_test,y_train,y_test = train_test_split(X,Y,test_size=0.30)

#Logistic Regression
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
model.fit(x_train,y_train)  
print("Accuracy on LR : ",model.score(x_test,y_test)*100)

#KN Classifier
from sklearn.neighbors import KNeighborsClassifier
model = KNeighborsClassifier()
model.fit(x_train,y_train)
print("Accuracy on KN : ",model.score(x_test,y_test)*100)

#Decision Tree
from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier()
model.fit(x_train,y_train)
print("Accuracy on DTree : ",model.score(x_test,y_test)*100)