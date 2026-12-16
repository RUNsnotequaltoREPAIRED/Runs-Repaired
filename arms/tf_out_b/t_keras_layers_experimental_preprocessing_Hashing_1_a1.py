"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.Hashing
tf.keras.layers.experimental.preprocessing.Hashing(num_bins,mask_value=None,salt=None,**kwargs)
"""
input_data = tf.constant(['dog', 'cat', 'chicken', 'dog', 'cat', 'dog', 'cat', 'chicken'])
hashing_layer = tf.keras.layers.Hashing(num_bins=10)
output = hashing_layer(input_data)