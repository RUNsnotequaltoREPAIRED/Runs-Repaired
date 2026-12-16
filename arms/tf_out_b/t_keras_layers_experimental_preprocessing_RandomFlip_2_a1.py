"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.RandomFlip
tf.keras.layers.experimental.preprocessing.RandomFlip(mode=HORIZONTAL_AND_VERTICAL,seed=None,**kwargs)
"""
inputs = tf.random.normal([10, 32, 32, 3])
flip = tf.keras.layers.RandomFlip()
outputs = flip(inputs)