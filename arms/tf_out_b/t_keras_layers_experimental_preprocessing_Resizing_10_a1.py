"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.Resizing
tf.keras.layers.experimental.preprocessing.Resizing(height,width,interpolation='bilinear',crop_to_aspect_ratio=False,**kwargs)
"""
input_data = np.random.random((1, 3, 3, 1))
output = tf.keras.layers.Resizing(height=2, width=2)(input_data)