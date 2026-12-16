"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.RandomContrast
tf.keras.layers.experimental.preprocessing.RandomContrast(factor,seed=None,**kwargs)
"""
input_data = np.random.random((1, 1))
contrast = tf.keras.layers.RandomContrast(factor=0.3, seed=1)
contrast_output = contrast(input_data)