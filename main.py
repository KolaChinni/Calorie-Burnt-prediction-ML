import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb
from sklearn.linear_model import LinearRegression,Lasso,Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,mean_absolute_error
from sklearn.preprocessing import StandardScaler,LabelEncoder

df1=pd.read_csv('Calories Prediction ML\calories.csv')
df2=pd.read_csv('Calories Prediction ML\exercise.csv')
data=pd.merge(df1,df2,how='outer')
#print(data.describe())
#-----------------Data visulalization-----------------
features=['Age','Height','Weight','Duration']
for i,col in enumerate(features):
    plt.subplot(2,2,i+1)
    x=data.sample(1000)
    sb.scatterplot(x=col,y='Calories',data=x)
plt.tight_layout()
plt.show()

features=data.select_dtypes(['float64']).columns
plt.figure(figsize=(15,10))
for i,col in enumerate(features):
    plt.subplot(2,3,i+1)
    sb.histplot(data[col],kde=True)
plt.tight_layout()
plt.show()

data['Gender']=data['Gender'].map({'male':1,'female':0})

plt.figure(figsize=(8,8))
sb.heatmap(data.corr() > 0.9,annot=True,cbar=False)
plt.show()
#------Data Cleaning----------
#print(data.head())
#print(data.info())
#print(data.head())
scaler=StandardScaler()
data=data.drop(['User_ID','Duration','Weight'],axis=1)
print(data)
x=data.drop(['Calories'],axis=1)


y=data['Calories'].values


x=scaler.fit_transform(x)


x_train,x_val,y_train,y_val=train_test_split(x,y,test_size=0.2,random_state=42)


models=[LinearRegression(),Lasso(),Ridge(),RandomForestRegressor(),DecisionTreeRegressor(random_state=42,max_depth=4),XGBRegressor()]
best_mae=float('inf')
best_model=None
for model in models:
    model.fit(x_train,y_train)
    predT=model.predict(x_train)
    predV=model.predict(x_val)
    print(f'---------{model}---------')
    print('Training error :',mean_squared_error(y_train,predT),mean_absolute_error(y_train,predT))
    print('validation error :',mean_squared_error(y_val,predV),mean_absolute_error(y_val,predV))
    mae=mean_absolute_error(y_val,predV)
    if mae<best_mae:
        best_mae=mae
        best_model=model


gender=int(input('Enter [1] for male [0] for female : '))
age=int(input('enter you age : '))
height=int(input('enter you height in centimeters : '))
heart_rate=int(input('enyter your heart rate : '))
body_temp=int(input('enter body temperature :'))
pred=np.array([[gender,age,height,heart_rate,body_temp]])
prediction=best_model.predict(pred)
print(f'calories are {prediction}')