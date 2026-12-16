import numpy as np
import tensorflow as tf

'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.nn.RNNCellDropoutWrapper
tf.nn.RNNCellDropoutWrapper(*args,**kwargs)
'''
print(tf.__version__)
x = np.random.rand(1, 10, 10)
print(x.shape)
cell = tf.keras.layers.LSTMCell(10)
cell_dropout = tf.nn.RNNCellDropoutWrapper(cell, input_keep_prob=0.5)
rnn = tf.keras.layers.RNN(cell_dropout, return_sequences=True, return_state=True)
rnn_output = rnn(x, initial_state=[tf.zeros((1, 10)), tf.zeros((1, 10))])
print(rnn_output[0].shape)
print(rnn_output[1].shape)
print(rnn_output[2].shape)

'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.nn.RNNCellResidualWrapper
tf.nn.RNNCellResidualWrapper(*args,**kwargs)
'''