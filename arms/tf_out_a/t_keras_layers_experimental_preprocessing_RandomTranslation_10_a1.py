import tensorflow as tf

input_data = tf.random.uniform(shape=(4, 32, 32, 3), minval=0, maxval=255)
layer = tf.keras.layers.RandomTranslation(height_factor=(-0.2, 0.2), width_factor=(-0.2, 0.2))
output_data = layer(input_data)