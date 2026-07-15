from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score 
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler # we use it to scale the features so that they have the same range and we dont fear that a feautre may dominate the others.
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay # we use it to display the confusion matrix


model = LogisticRegression() # we create an instance of the logistic regression model

#data preprocessing

df = pd.read_csv('framingham.csv') # we read the data from the csv file
print(df.head()) # we display the first 5 rows of the data
df.drop(columns=['education'],inplace=True) # we drop the education column because it is not useful for our model , and inplace=True means that we modify the original dataframe instead of creating a new one.
df = df[df['cigsPerDay'].notna()] # we drop the rows where cigsPerDay is NaN because it is not possible to have a NaN value for this feature.
df = df[df['BMI'].notna()]
df = df[df['totChol'].notna()]
df = df[df['heartRate'].notna()]
#=================================================================================================================================================================
# when we do df[...] that ... are a mask ( a  condition ) that we pass to pandas in which he keeps only the rows that satisfy that condition and drops the others.
#so for example if we do df[df['age']>0] it means we drop all the rows that have age less then or equal to 0 and keep the others.
#=================================================================================================================================================================

df['BPMeds'] = df['BPMeds'].fillna(0) 
#na refears to not available values and fillna means that we fill the NaN values with the value that we pass to it
mean = df['glucose'].mean() # we calculate the mean of the glucose column
df['glucose']= df['glucose'].fillna(mean) # we fill the NaN values in the glucose column with the mean value of that column

#print(df.isna().sum()) # we display the number of NaN values in each columna

y = np.array(df['TenYearCHD']) 
x= np.array(df.drop(columns=['TenYearCHD'])) 
x_scaled=StandardScaler().fit_transform(x) # we scale the features so that they have the same range and we dont fear that a feautre may dominate the others.
X_train,X_test,Y_train,Y_test = train_test_split(x_scaled,y,test_size=0.25,random_state=42) # we split the data into training and testing sets , test_size=0.25 means that we keep 25% of the data for testing and 75% for training , random_state=42 means that we use a fixed random seed so that we can reproduce the results.

#now we train the model 
model.fit(X_train,Y_train) # we fit the model to the training data
accuracy= model.score(X_test,Y_test) # we calculate the accuracy of the model on the test data
print("Accuracy: ",round(accuracy*100,2),"%") # we display the accuracy of the model

#the confussion matrix 
y_pred = model.predict(X_test) 
conf_matrix = confusion_matrix(Y_test, y_pred)
disp = ConfusionMatrixDisplay(conf_matrix, display_labels=['0','1'])
plt.figure(figsize=(8,6))
plt.title("Confusion Matrix")
disp.plot(cmap=plt.cm.Reds)
plt.show() # we display the confusion matrix