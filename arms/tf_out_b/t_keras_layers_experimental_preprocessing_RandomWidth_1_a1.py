"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.RandomWidth
tf.keras.layers.experimental.preprocessing.RandomWidth(factor,interpolation='bilinear',seed=None,**kwargs)
"""
input_data = np.random.random((1, 32, 32, 3))
layer = tf.keras.layers.RandomWidth(factor=0.5)
output = layer(input_data)
layer = tf.keras.layers.RandomWidth(factor=0.5, interpolation='nearest')
output = layer(input_data)