import tensorflow as tf

input_data = tf.random.uniform(shape=(2, 3, 2), dtype=tf.float32)
weights = {'out': tf.random.normal(shape=(3, 2), dtype=tf.float32)}
biases = {'out': tf.random.normal(shape=(2,), dtype=tf.float32)}
rnn_layer = tf.keras.layers.RNN(tf.keras.layers.SimpleRNNCell(2))
rnn_layer.build(tf.TensorShape((None, 3, 2)))
outputs = rnn_layer