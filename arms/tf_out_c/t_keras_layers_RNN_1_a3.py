# Task 1: import TensorFlow 2.10.0
import tensorflow as tf

# Task 2: Generate input data
input_data = tf.random.uniform(shape=(2, 3, 2), dtype=tf.float32)
weights = {'out': tf.random.normal(shape=(3, 2), dtype=tf.float32)}
biases = {'out': tf.random.normal(shape=(2,), dtype=tf.float32)}

# Task 3: Call the API tf.keras.layers.RNN
# tf.keras.layers.RNN(cell,return_sequences=False,return_state=False,go_backwards=False,stateful=False,unroll=False,time_major=False,**kwargs)
rnn_layer = tf.keras.layers.RNN(tf.keras.layers.SimpleRNNCell(2))
rnn_layer.build((None, 3, 2))
outputs = rnn_layer