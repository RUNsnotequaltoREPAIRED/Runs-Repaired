"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.Hashing
tf.keras.layers.experimental.preprocessing.Hashing(num_bins,mask_value=None,salt=None,**kwargs)
"""
inputs = tf.keras.Input(shape=(3,), dtype=tf.string)
outputs = tf.keras.layers.Hashing(num_bins=5)(inputs)
model = tf.keras.Model(inputs, outputs)
input_data = tf.constant([['a', 'b', 'c'], ['c', 'b', 'a']])
output_data = model.predict(input_data)