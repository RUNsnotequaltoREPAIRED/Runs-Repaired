import tensorflow as tf

x = tf.random.normal([2, 2])
optimizer = tf.optimizers.Optimizer(name='SGD', learning_rate=0.01)