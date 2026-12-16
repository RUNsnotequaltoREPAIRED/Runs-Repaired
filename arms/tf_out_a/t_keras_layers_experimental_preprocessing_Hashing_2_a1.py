import tensorflow as tf

inputs = tf.keras.Input(shape=(3,), dtype=tf.string)
outputs = tf.keras.layers.Hashing(num_bins=5)(inputs)
model = tf.keras.Model(inputs, outputs)
input_data = tf.constant([['a', 'b', 'c'], ['c', 'b', 'a']])
output_data = model.predict(input_data)