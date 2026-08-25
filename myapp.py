import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris

iris=load_iris()

x_train,x_test,y_train,y_test = train_test_split(iris.data,iris.target,test_size=0.3,random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(x_train,y_train)

accuracy=model.score(x_test,y_test)
st.title("Iris Flower Classification")
st.write("Iris flower measurements")
st.write("Accuracy:",accuracy)

sepal_length=st.number_input("Sepal Length",0.0,10.0,5.1)
sepal_width=st.number_input("Sepal Width",0.0,10.0,3.4)
petal_length=st.number_input("Petal Length",0.0,10.0,1.4)
petal_width=st.number_input("Petal Width",0.0,10.0,0.2)

if st.button("predict"):
  data=[[sepal_length,sepal_width,petal_length,petal_width]]
  prediction=model.predict(data)
  species=iris.target_names[prediction[0]]
  st.success("species:"+species.upper())
st.write("Built using streamlit and scikit-learn")
