#Imports
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
from tensorflow.keras.utils import to_categorical

df = pd.read_csv('Iris.csv',encoding='latin1')

print(df.info())
print(df.head())

#Visuals
plt.figure()
sns.pairplot(df,hue='Species')
plt.show()


# Splitting Data
x = df.drop(columns=['Id','Species'],axis=1)
y = df['Species']

encoder = LabelEncoder()
y_int = encoder.fit_transform(y)

x_train,x_test,y_train,y_test = train_test_split(x,y_int,test_size=0.2,random_state=42,stratify=y_int)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

#Training a perceptron

per = Perceptron(max_iter = 1000,random_state=42)

per.fit(x_train_scaled,y_train)

y_pred_perceptron = per.predict(x_test_scaled)

print("\n---------------- Preceptron Results ----------------")
print('Accuracy Score :- ', accuracy_score(y_test,y_pred_perceptron))
print('Classification report :-' , classification_report(y_test,y_pred_perceptron))
print('Confusion matrix :- ', confusion_matrix(y_test,y_pred_perceptron))


# One hot encoding
y_train_cat = to_categorical(y_train,num_classes = 3)
y_test_cat = to_categorical(y_test,num_classes=3)

#ANN
model = Sequential([
    Dense(16,input_dim = 4,activation='relu'),
    Dense(8,activation='relu'),
    Dense(3,activation='softmax')
])

model.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])

history = model.fit(x_train_scaled,y_train_cat,epochs=100,batch_size=8,validation_split = 0.2,verbose=1)
loss,acc = model.evaluate(x_test_scaled,y_test_cat,verbose=0)


plt.figure(figsize=(11,4))
plt.plot(history.history['accuracy'],label='train acc')
plt.plot(history.history['val_accuracy'],label='validation accuracy')

plt.show()
