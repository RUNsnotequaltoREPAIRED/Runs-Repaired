"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.CenterCrop
tf.keras.layers.experimental.preprocessing.CenterCrop(height,width,**kwargs)
"""
inputs = tf.random.uniform((4, 10, 10, 3))
center_crop = tf.keras.layers.CenterCrop(height=4, width=4)
outputs = center_crop(inputs)