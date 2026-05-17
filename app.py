import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder

model = tf.keras.models.load_model('model.h5')

with open('label_encoder_geo.pkl','rb') as file:
    label_encoder_geo = pickle.load(file)


with open('one_hot_geo.pkl','rb') as file:
    one_hot_geo = pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler = pickle.load(file)

st.title('Customer Churn Prediction: Please give data of your employee to analyse')

geography = st.selectbox('Geography',one_hot_geo.categories_[0])
gender = st.selectbox('Gender',label_encoder_geo.classes_)
age = st.slider('Age',18,92)
balance = st.number_input('Balance')
credit_score = st.number_input('Credit score')
estimated_salary = st.number_input('Estimated salary')
tenure = st.slider('Tenure',0,10)
number_of_pd= st.slider('Number of Products',1,4)
has_card=st.selectbox('Has credit card',[0,1])
is_active = st.selectbox('Is an Active member',[0,1])

input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label_encoder_geo.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [number_of_pd],
    'HasCrCard': [has_card],
    'IsActiveMember': [is_active],
    'EstimatedSalary': [estimated_salary]
})

print(input_data)
# One-hot encode 'Geography'
geo_encoded = one_hot_geo.transform([[geography]]).toarray()
geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=one_hot_geo.get_feature_names_out()
)

input_data = pd.concat([input_data.reset_index(drop=True),geo_encoded_df],axis=1)

input_data_scaled = scaler.transform(input_data)

prediction = model.predict(input_data_scaled)
prediction_proba = prediction[0][0]

if prediction_proba<0.5:
    st.write('The customer is likely to churn')
else:
    st.write('The customer is not likely to churn')