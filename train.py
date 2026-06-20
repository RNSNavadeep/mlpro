import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
import joblib
df=pd.read_csv("StudentsPerformance.csv")
df["avg"]=(df["math score"]+df["reading score"]+df["writing score"])/3
df["result"]=df["avg"].apply(lambda x: 1 if x>=40 else 0)
cl=["gender","race/ethnicity","parental level of education","lunch","test preparation course"]
oe=OrdinalEncoder()
df[cl]=oe.fit_transform(df[cl])
df["test preparation course"].replace(to_replace=[0,1],value=[1,0],inplace=True)
x=df.drop("result",axis=1)
y=df["result"]
#print(x.columns)
xtr,xte,ytr,yte=train_test_split(x,y,test_size=0.25,random_state=42)
lr=LogisticRegression()
lr.fit(xtr,ytr)
pred=lr.predict(xte)
print("modle accuracy score is:",accuracy_score(yte,pred)*100,"%")
print(classification_report(yte,pred))


joblib.dump(lr, "perfomance.joblib")
joblib.dump(oe, "encoder.joblib")
print("model saved")

model=joblib.load("perfomance.joblib")
print(model)
print(x.columns)
