"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.RandomHeight
tf.keras.layers.experimental.preprocessing.RandomHeight(factor,interpolation='bilinear',seed=None,**kwargs)
"""
inputs = np.random.random((3, 32, 32, 3))
random_height = tf.keras.layers.RandomHeight(factor=0.5)
outputs = random_height(inputs)