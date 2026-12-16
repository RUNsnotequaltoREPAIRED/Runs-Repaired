"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.LSTMCell
tf.keras.layers.LSTMCell(units,activation='tanh',recurrent_activation='sigmoid',use_bias=True,kernel_initializer='glorot_uniform',recurrent_initializer='orthogonal',bias_initializer='zeros',unit_forget_bias=True,kernel_regularizer=None,recurrent_regularizer=None,bias_regularizer=None,kernel_constraint=None,recurrent_constraint=None,bias_constraint=None,dropout=0.0,recurrent_dropout=0.0,**kwargs)
"""
import numpy as np
import tensorflow as tf

x = np.random.rand(32, 10, 8)
y = np.random.randint(10, size=(32, 10))
cell = tf.keras.layers.LSTMCell(10)
outputs = []
state = cell.get_initial_state(batch_size=32, dtype=tf.keras.backend.floatx())
for t in range(10):
    (output, state) = cell(x[:, t, :], state)
    outputs.append(output)
output = tf.stack(outputs, axis=1)
model = tf.keras.Sequential()
model.add(tf.keras.layers.Embedding(input_dim=1000, output_dim=64))
model.add(tf.keras.layers.LSTM(128))