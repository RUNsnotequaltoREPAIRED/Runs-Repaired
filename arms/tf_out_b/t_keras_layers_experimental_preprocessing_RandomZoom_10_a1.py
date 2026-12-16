"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.RandomZoom
tf.keras.layers.experimental.preprocessing.RandomZoom(height_factor,width_factor=None,fill_mode='reflect',interpolation='bilinear',seed=None,fill_value=0.0,**kwargs)
"""
input_data = np.random.random((3, 5, 5, 3))
layer = tf.keras.layers.RandomZoom(height_factor=0.5, width_factor=0.5)
output = layer(tf.convert_to_tensor(input_data))