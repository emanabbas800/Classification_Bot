import streamlit as st                                 # user interface front end          # app bananay ka lia
import pandas as pd                                    # to create data in dataframe       # data ku table ma handle krna ka lia
from sklearn.datasets import load_iris                 # importing iris dataset from scikit-learn     # load_iris flower ka dataset laane ke lia
from sklearn.ensemble import RandomForestClassifier    # importing machine learning classification algorithm from scikit-learn    # RandomForestClassifier machine learning model banane ka lia

# Terminal:
# pip install scikit-learn

@st.cache_data             # is sa data bar bar load ni krna paray ga          # creating cache    # temporary memory

def load_data():            # function banaya ha
    iris = load_iris()
    df = pd.DataFrame(iris.data,columns=iris.feature_names)
    df["species"] = iris.target
    return df,iris.target_names

df,target_names = load_data()

model = RandomForestClassifier()                 # model banaya ha

model.fit(df.iloc[:,:-1],df["species"])   # .fit model train kia ha  # : pura dataframe uthayuu :-1 is ma sa last wala ni lana matlab species

st.sidebar.title("Input Features")

sepal_lengh = st.sidebar.slider("Sepal Length",float(df["sepal length (cm)"].min()),float(df["sepal length (cm)"].max()))
sepal_width = st.sidebar.slider("Sepal Width",float(df["sepal width (cm)"].min()),float(df["sepal width (cm)"].max()))
petal_lengh = st.sidebar.slider("Petal Length",float(df["petal length (cm)"].min()),float(df["petal length (cm)"].max()))
petal_width = st.sidebar.slider("Petal Width",float(df["petal width (cm)"].min()),float(df["petal width (cm)"].max()))

# Create input data with column names
input_data = pd.DataFrame([[sepal_lengh, sepal_width, petal_lengh, petal_width]],columns=["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"])

# Prediction
prediction = model.predict(input_data)
predicted_species = target_names[prediction[0]]

# Prediction:

prediction = model.predict(input_data)            # model.predict  model ik number data ha (0,1,2 )
predicted_species = target_names[prediction[0]]   # target_names number ku actual flower name ma convert karta ha

st.title("Prediction :")
st.write(f"The Predicted Species is : {predicted_species}")

# Terminal:
# streamlit run classification.py
 


