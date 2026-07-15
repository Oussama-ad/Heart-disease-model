from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score 
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler # we use it to scale the features so that they have the same range and we dont fear that a feautre may dominate the others.



model = LogisticRegression() # we create an instance of the logistic regression model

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

print(df.isna().sum()) # we display the number of NaN values in each columna