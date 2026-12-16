"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.Rescaling
tf.keras.layers.experimental.preprocessing.Rescaling(scale,offset=0.0,**kwargs)
"""
input_data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]).astype(np.float32)
layer = tf.keras.layers.Rescaling(1.0 / 255)
output = layer(input_data)