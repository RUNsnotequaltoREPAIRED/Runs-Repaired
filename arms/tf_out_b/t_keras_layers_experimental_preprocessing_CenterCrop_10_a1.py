"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.CenterCrop
tf.keras.layers.experimental.preprocessing.CenterCrop(height,width,**kwargs)
"""
input_data = tf.random.normal([2, 30, 30, 3])
center_crop = tf.keras.layers.CenterCrop(height=20, width=20)
output_data = center_crop(input_data)