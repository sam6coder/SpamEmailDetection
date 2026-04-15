# Spam Email Detection Using LSTM 

This project focuses on detecting spam or Ham (non Spam ) messages by training Model using Dataset .
The dataset used contained labeled messages , which were first pre processed by removing stop words, punctuations and cleaned the text. To handle class imbalance , downsampling techniques were used in dataset .

For text processing, Tokenization was performed to convert messages into numerical sequences , followed by padding to ensure uniform input length for the model.

A Deep Learning Model was implemented using an embedding layer and LSTM to capture contextual relationships in text. Model was trained on processed dataset and evaluated using accuracy and loss metrics .

The final system allowed user to input a custom message via terminal and  predicts whether its spam or not in real time .

