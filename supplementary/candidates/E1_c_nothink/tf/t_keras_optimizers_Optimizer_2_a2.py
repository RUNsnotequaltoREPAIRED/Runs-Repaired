import tensorflow as tf

# Task 1: import TensorFlow 2.10.0
# Task 2: Generate input data
x = tf.random.normal([2, 2])
y = tf.random.normal([2, 2])
# Task 3: Call the API tf.keras.optimizers.Optimizer
# tf.keras.optimizers.Optimizer(learning_rate, name, gradient_aggregator=None, gradient_transformers=None, **kwargs)
optimizer = tf.keras.optimizers.Optimizer(name='SGD', learning_rate=0.01)