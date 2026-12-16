"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.RandomTranslation
tf.keras.layers.experimental.preprocessing.RandomTranslation(height_factor,width_factor,fill_mode='reflect',interpolation='bilinear',seed=None,fill_value=0.0,**kwargs)
"""
input_data = tf.random.uniform(shape=[1, 2, 2, 3])
layer = tf.keras.layers.RandomTranslation(height_factor=0.5, width_factor=0.5)
output_data = layer(input_data)