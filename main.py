import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import string
import nltk
from nltk.corpus import stopwords
from wordcloud import WordCloud
nltk.download('stopwords')

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

import warnings 

# load dataset
data= pd.read_csv('spam_ham_dataset.csv')

# Balance the datasheet
ham_msg= data[data['label']=='ham']
spam_msg= data[data['label']=='spam']

ham_msg_balanced= ham_msg.sample(n= len(ham_msg),random_state=42)
balanced_data= pd.concat([ham_msg_balanced,spam_msg]).reset_index(drop=True)

# Visualization
sns.countplot(x='label',data=balanced_data)
plt.title('Distribution of Spam & Ham Emails')
plt.xticks(ticks=[0,1],label=['Ham(Not Spam)','Spam'])
plt.show()

#Clean the text
balanced_data['text']=balanced_data['text'].str.replace('Subject','')
balanced_data.head()

punctuation_list= string.punctuation
def remove_pnc(text):
    temp= str.maketrans('','',punctuation_list)
    return text.translate(temp)
balanced_data['text']= balanced_data['text'].apply(lambda x:remove_pnc(x))
balanced_data.head()
def remove_stopwords(text):
    stop_words= stopwords.words('english')
    imp_words=[]
    for word in str(text).split():
        word= word.lower()

        if word not in stop_words:
            imp_words.append(word)
    output= " ".join(imp_words)
    return output

balanced_data['text']=balanced_data['text'].apply(lambda text:remove_stopwords(text))
balanced_data.head()

#Tokenization & Padding
train_X, test_X ,train_Y, test_Y= train_test_split(balanced_data['text'], balanced_data['label'], test_size=0.2, random_state=42 )

tokenizer= Tokenizer()
tokenizer.fit_on_texts(train_X)

train_sequences= tokenizer.texts_to_sequences(train_X)
test_sequences= tokenizer.texts_to_sequences(test_X)

max_len=100
train_sequences= pad_sequences(train_sequences,maxlen=max_len, padding= 'post', truncating= 'post')
test_sequences= pad_sequences(test_sequences, maxlen= max_len, padding= 'post', truncating= 'post')

train_Y= (train_Y=='spam').astype(int)
test_Y= (test_Y=='spam').astype(int)

#Define the model
model= tf.keras.models.Sequential([
    tf.keras.layers.Embedding(input_dim= len(tokenizer.word_index)+1, output_dim=32, input_length=max_len),
    tf.keras.layers.LSTM(16),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1,activation='sigmoid')
])

model.compile(
    loss= 'binary_crossentropy',
    optimizer= 'adam',
    metrics=['accuracy']
)
model.summary()

#Train the model
es= EarlyStopping(patience= 3, monitor= 'val_accuracy', restore_best_weights= True)
lr= ReduceLROnPlateau(patience=2, monitor='val_loss' , factor=0.5, verbose=0)
history= model.fit(
    train_sequences,train_Y, 
    validation_data= (test_sequences, test_Y),
    epochs= 20,
    batch_size=32,
    callbacks=[lr,es]
)

test_loss, test_accuracy= model.evaluate(test_sequences, test_Y)
print('TEST LOSS:',test_loss)
print('TEST ACCURACY :',test_accuracy)

while  True:
    msg= input("\n Enter message or type exit :")
    if msg.lower()=='exit':
        break

    # pre process
    msg= remove_stopwords(msg)

    # text to sequences
    seq= tokenizer.texts_to_sequences([msg])
    
    # padding
    padded= pad_sequences(seq, maxlen=max_len, padding='post',truncating='post')

    # prediction
    prediction = model.predict(padded)

    # output
    if prediction[0][0]>0.5:
        print("SPAM")
    else:
        print("NOT SPAM")