"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.RandomContrast
tf.keras.layers.experimental.preprocessing.RandomContrast(factor,seed=None,**kwargs)
"""
input_data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
input_layer = tf.keras.layers.Input(shape=(3,))
output_layer = tf.keras.layers.RandomContrast(factor=0.2, seed=10)(input_layer)
model = tf.keras.Model(inputs=input_layer, outputs=output_layer)