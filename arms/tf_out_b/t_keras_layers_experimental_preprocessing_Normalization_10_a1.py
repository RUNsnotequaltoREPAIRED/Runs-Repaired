"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.Normalization
tf.keras.layers.experimental.preprocessing.Normalization(axis=-1,mean=None,variance=None,**kwargs)
"""
inputs = tf.range(10)[:, None]
normalization = tf.keras.layers.Normalization(axis=-1, mean=None, variance=None)
normalization.adapt(inputs)