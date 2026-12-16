import tensorflow as tf

x = tf.random.normal([2, 2])
y = tf.random.normal([2, 2])
optimizer = tf.keras.optimizers.SGD(name='SGD', learning_rate=0.01)