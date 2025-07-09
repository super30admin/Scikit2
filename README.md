# Scikit2

1 Problem 1 : Deploy a Machine Learning Model using Streamlit Library ( https://www.geeksforgeeks.org/deploy-a-machine-learning-model-using-streamlit-library/)


------------------------------------------------
#1. Importing Libraries and Dataset
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("iris.csv")

#Training the Model

df.drop('Id', axis=1, inplace=True)

X = df.drop('Species', axis=1)
y = df['Species']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model accuracy: {accuracy * 100:.2f}%")


#Saving the Model

import pickle

with open("classifier.pkl", "wb") as model_file:
    pickle.dump(model, model_file)

#Deploying with Streamlit

import streamlit as st
import pickle
import numpy as np

with open("classifier.pkl", "rb") as model_file:
    model = pickle.load(model_file)

st.title("Iris Species Classifier")
st.write("Enter the flower measurements to classify the species.")

sepal_length = st.slider("Sepal Length (cm)", min_value=4.0, max_value=8.0, step=0.1)
sepal_width = st.slider("Sepal Width (cm)", min_value=2.0, max_value=5.0, step=0.1)
petal_length = st.slider("Petal Length (cm)", min_value=1.0, max_value=7.0, step=0.1)
petal_width = st.slider("Petal Width (cm)", min_value=0.1, max_value=2.5, step=0.1)

if st.button("Predict"):
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(features)
    st.write(f"Predicted Iris Species: {prediction[0]}")




-----------------------------------------------




2 Problem 2 : Machine Learning Model with Teachable Machine	(	https://www.geeksforgeeks.org/machine-learning-model-with-teachable-machine/)


------------------------------------------------
Teachable Machine by Google is a web-based tool that allows users to create machine learning models without writing any code. It is designed to be intuitive and user-friendly, enabling even non-technical users to build and train models using images, sounds, or poses. The process begins with selecting the type of project—most commonly an Image Project—followed by collecting or uploading labeled data for different classes, such as photos of different foods or gestures. Users can train their model by clicking the "Train Model" button, with options to customize hyperparameters like epochs, batch size, and learning rate to improve accuracy. Once training is complete, the model can be tested in real-time and exported for deployment using platforms like TensorFlow\.js, TensorFlow Lite, or as a downloadable Keras model.

Teachable Machine is especially useful for educational purposes, hobby projects, or quick prototyping. It supports multiple use cases, such as image classification (e.g., recognizing objects or food), pose detection (e.g., identifying standing vs. sitting), and audio recognition (e.g., detecting claps or specific voice commands). One of the tool’s key strengths is its simplicity—it requires no specialized hardware or software, making machine learning accessible to students, educators, and hobbyists. By offering an easy pathway to explore artificial intelligence concepts, Teachable Machine serves as a powerful introduction to the world of machine learning.



------------------------------------------------


3 Problem 3 : Implementing PCA in Python with scikit-learn	(	https://www.geeksforgeeks.org/implementing-pca-in-python-with-scikit-learn/)

-----------------------------------------------
#Implementing PCA in Python with scikit-learn

#Import necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report

#load data
df = pd.read_csv('data.csv')
df.head()

#Data Cleaning and Preprocessing
df.drop(['id', 'Unnamed: 32'], axis=1, inplace=True)
df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

#Separate Features and Target
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']

#Standardize the Data

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(X_scaled[:2])

#pply PCA Algorithm

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print(X_pca[:2])


#Explained Variance

print("Explained variance:", pca.explained_variance_ratio_)
print("Cumulative:", np.cumsum(pca.explained_variance_ratio_))

#Visualization Before vs After PCA

plt.figure(figsize=(8,6))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, cmap='coolwarm', edgecolor='k')
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Original Data (First Two Features)")
plt.colorbar(label="Diagnosis")
plt.show()

plt.figure(figsize=(8,6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='coolwarm', edgecolor='k')
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Transformed Data")
plt.colorbar(label="Diagnosis")
plt.show()

#Train a Model on PCA Data
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))

#Confusion Matrix

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Benign', 'Malignant'],
            yticklabels=['Benign', 'Malignant'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

#Reconstruct Data and Check Information Loss
X_reconstructed = pca.inverse_transform(X_pca)
reconstruction_loss = np.mean((X_scaled - X_reconstructed) ** 2)
print(f"Reconstruction Loss: {reconstruction_loss:.4f}")










------------------------------------------------




4 Problem 4 : Pipelines – Python and scikit-learn	(	https://www.geeksforgeeks.org/pipelines-python-and-scikit-learn/)


------------------------------------------------
#Pipelines - Python and scikit-learn

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
# import some data within sklearn for iris classification 
iris = datasets.load_iris()
X = iris.data 
y = iris.target

# Splitting data into train and testing part
# The 25 % of data is test size of the data 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25)
# importing pipes for making the Pipe flow
from sklearn.pipeline import Pipeline
# pipe flow is :
# PCA(Dimension reduction to two) -> Scaling the data -> DecisionTreeClassification 
pipe = Pipeline([('pca', PCA(n_components = 2)), ('std', StandardScaler()), ('decision_tree', DecisionTreeClassifier())], verbose = True)

# fitting the data in the pipe
pipe.fit(X_train, y_train)

# scoring data 
from sklearn.metrics import accuracy_score
print(accuracy_score(y_test, pipe.predict(X_test)))


#Hyper parameters: 

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
# import some data within sklearn for iris classification 
iris = datasets.load_iris()
X = iris.data 
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25)

from sklearn.pipeline import Pipeline
pipe = Pipeline([('pca', PCA(n_components = 2)), ('std', StandardScaler()), ('Decision_tree', DecisionTreeClassifier())], verbose = True)

pipe.fit(X_train, y_train)

# to see all the hyper parameters
pipe.get_params()



------------------------------------------------
