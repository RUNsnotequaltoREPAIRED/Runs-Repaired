import tensorflow as tf
x = tf.random.normal([2, 5, 8])
out = tf.keras.layers.Conv1D(filters=3, kernel_size=2)(x)