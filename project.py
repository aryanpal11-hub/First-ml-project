import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
df=pd.read_csv("/Users/aryanpal/Desktop/python/FIRSTMLPROJECT/Algerian_forest_fires_dataset_UPDATE.csv",header=1)
print(df.head())
print(df.sample)
print(df.info())
print(df.describe())
#missing values
print(df.isnull().sum())
print(df[df.isnull().any(axis=1)])
df.loc[:122,"region"]=0
df.loc[122:,"region"]=1
df["region"]=df["region"].astype(int)
df=df.dropna().reset_index(drop=True)
print(df.sample)
print(df.isnull().sum())
df=df.drop(122).reset_index(drop=True)
df.columns=df.columns.str.strip()
print(df.columns)
df[['day','month','year','Temperature','RH','Ws']] = df[['day','month','year','Temperature','RH','Ws']].astype(int)
objects=df.select_dtypes(include='object').columns
print(objects)
for i in objects:
    if i!='Classes':
        df[i]=df[i].astype(float)
print(df.info())        
#now i will drop coloumns which are not important in model training 
df=df.drop(['day','month','year'],axis=1)
print(df.sample(10))
print(df['Classes'].value_counts())
df['Classes']=np.where(df['Classes'].str.contains("not fire"),0,1)
print(df.head())
print(df['Classes'].value_counts())
print(df.corr())
print(df.head())
y=df['FWI']
x=df.drop('FWI',axis=1)
print(y)
print(x)
# now we are training our model
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.25,random_state=42)
#now we will dot the feature selection using heatmap and corr 
plt.figure(figsize=(12,10))
correlation=x_train.corr()
# sns.heatmap(correlation,annot=True)
#plt.show()
## now we will seperate those columns who are highly correalted 
def correaltion(dataset,threshold):
    corr_set=set()
    corr_matrix=dataset.corr()
    for i in range(len(corr_matrix.columns)):
        for j in range(i):
            if(abs(corr_matrix.iloc[i,j])>threshold):
                name=corr_matrix.columns[i]
                colname=corr_set.add(name)
    return corr_set
multicolinarcolumn=correaltion(x_train,0.85)
## remove the multicolinaer columns
x_train= x_train.drop(multicolinarcolumn,axis=1)           
x_test= x_test.drop(multicolinarcolumn,axis=1)
print("neq train data")
print(x_train)
print("new test data ")
print(x_test)
##coming to the standardisation of the x_trAIN AND TEST DATA
from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
x_train_scaled=scaler.fit_transform(x_train)
x_test_scaled=scaler.transform(x_test)
print(x_train_scaled) 
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score
regression=LinearRegression()
regression.fit(x_train_scaled,y_train)
y_predict=regression.predict(x_test_scaled)
print("score=",r2_score(y_test,y_predict))
print("mean=",mean_absolute_error(y_test,y_predict))
# plt.scatter(y_test,y_predict)
##lasso regression model
print("lasso regression")
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score
regression=Lasso()
regression.fit(x_train_scaled,y_train)
y_predict=regression.predict(x_test_scaled)
print("score=",r2_score(y_test,y_predict))
print("mean=",mean_absolute_error(y_test,y_predict))
# plt.scatter(y_test,y_predict)
# plt.show()
#now we will se all cross validation model by ridge and lasso and elasticnet
from sklearn.linear_model import LassoCV
l=LassoCV(cv=5)
l.fit(x_train_scaled,y_train)
l_predict=l.predict(x_test_scaled)
print("lasso alpha value",l.alpha_)
print("lasso alpha value",l.mse_path_)
print("lasso score=",r2_score(y_test,l_predict))
print(" lasso mean=",mean_absolute_error(y_test,l_predict))
plt.scatter(l_predict,y_test)
plt.show()



