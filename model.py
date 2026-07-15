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
