import tensorflow as tf

inputs = tf.random.uniform((4, 10, 10, 3))
center_crop = tf.keras.layers.CenterCrop(height=4, width=4)
outputs = center_crop(inputs)
print(outputs.shape)