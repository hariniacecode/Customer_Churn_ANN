import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.preprocessing import OneHotEncoder
import pickle


data = pd.read_csv('Churn_Modelling.csv')
print(data.head())
data = data.drop(['RowNumber','CustomerId','Surname'],axis=1)
label_encoder_gender = LabelEncoder()
data['Gender']=label_encoder_gender.fit_transform(data['Gender'])
print(data.head())
one_hot_geo = OneHotEncoder()
geo_encoder = one_hot_geo.fit_transform(data[['Geography']])
print(geo_encoder)
print(one_hot_geo.get_feature_names_out())
datas = geo_encoder.toarray()

geo_encoded_df= pd.DataFrame(datas,columns=one_hot_geo.get_feature_names_out())
print(geo_encoded_df)
data = pd.concat([data.drop(['Geography'],axis=1),geo_encoded_df],axis=1)
print(data)

with open('label_encoder_geo.pkl','wb') as file:
    pickle.dump(label_encoder_gender,file)

with open('one_hot_geo.pkl','wb') as file:
    pickle.dump(one_hot_geo,file)

scaler = StandardScaler()
X=data.drop('Exited',axis=1)
y=data['Exited']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print(X_train)
print(X_test)

with open('scaler.pkl','wb') as file:
    pickle.dump(scaler,file)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping,TensorBoard
import datetime
#Build our ANN model
model = Sequential([
    Dense(64,activation='relu',input_shape=(X_train.shape[1],)),
    Dense(32,activation='relu'),
    Dense(1,activation='sigmoid')
])
print(model.summary())
opt = tf.keras.optimizers.Adam(learning_rate=0.01)
model.compile(optimizer=opt,loss="binary_crossentropy",metrics=['accuracy'])

#tensorboard
log_dir="logs/fit" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
tensorflow_callback=TensorBoard(log_dir=log_dir,histogram_freq=1)

## Set up early stopping
early_stopping_callback=EarlyStopping(monitor='val_loss',patience=10,restore_best_weights=True)
#Train the model
history = model.fit(
    X_train,y_train,validation_data=(X_test,y_test),epochs=100,
    callbacks=[tensorflow_callback,early_stopping_callback]
)

model.save('model.h5')
import os
os.system(f"tensorboard --logdir={log_dir}")

model.load_model('model.h5')

with open('label_encoder_geo.pkl','rb') as file:
    label_encoder_gender=pickle.load(file)

with open('one_hot_geo.pkl','rb') as file:
    one_hot_geo=pickle.load(file)


with open('scaler.pkl,'rb'') as file:
    scaler=pickle.load(file)