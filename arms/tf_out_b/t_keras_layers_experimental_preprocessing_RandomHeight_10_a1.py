"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.RandomHeight
tf.keras.layers.experimental.preprocessing.RandomHeight(factor,interpolation='bilinear',seed=None,**kwargs)
"""
input_data = np.random.random((5, 224, 224, 3))
layer = tf.keras.layers.RandomHeight(factor=0.5)
output = layer(input_data)