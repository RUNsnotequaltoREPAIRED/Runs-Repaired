'\nTask 1: import TensorFlow 2.10.0\nTask 2: Generate input data\nTask 3: Call the API tf.nn.RNNCellDropoutWrapper\ntf.nn.RNNCellDropoutWrapper(*args,**kwargs)\n'
import tensorflow as tf
import numpy as np
tf.__version__
x = np.random.rand(1, 10, 10)
x.shape
cell = tf.keras.layers.LSTMCell(10)
cell_dropout = tf.nn.RNNCellDropoutWrapper(cell, input_keep_prob=0.5)
rnn = tf.keras.layers.RNN(cell_dropout, return_sequences=True, return_state=True)
rnn.build(tf.TensorShape((None, 10)))
rnn_output = rnn(x)
rnn_output[0].shape
rnn_output[1].shape
rnn_output[2].shape
'\nTask 1: import TensorFlow 2.10.0\nTask 2: Generate input data\nTask 3: Call the API tf.nn.RNNCellResidualWrapper\ntf.nn.RNNCellResidualWrapper(*args,**kwargs)\n'