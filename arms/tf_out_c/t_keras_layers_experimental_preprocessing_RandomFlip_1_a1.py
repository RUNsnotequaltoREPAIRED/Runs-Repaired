"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.RandomFlip
tf.keras.layers.experimental.preprocessing.RandomFlip(mode=HORIZONTAL_AND_VERTICAL,seed=None,**kwargs)
"""
input_data = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype=np.int32)
flip = tf.keras.layers.RandomFlip(mode='horizontal')
result = flip(input_data)
flip = tf.keras.layers.RandomFlip(mode='vertical')
result = flip(input_data)
flip = tf.keras.layers.RandomFlip(mode='horizontal_and_vertical')
result = flip(input_data)