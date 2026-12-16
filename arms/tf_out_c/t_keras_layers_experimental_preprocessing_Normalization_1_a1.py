"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.Normalization
tf.keras.layers.experimental.preprocessing.Normalization(axis=-1,mean=None,variance=None,**kwargs)
"""
x = np.random.randint(0, 100, (100, 1))
norm = tf.keras.layers.Normalization(axis=-1, mean=None, variance=None)
norm.adapt(x)
y = norm(x)