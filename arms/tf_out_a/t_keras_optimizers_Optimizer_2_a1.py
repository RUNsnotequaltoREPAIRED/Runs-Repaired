# Task 1: import TensorFlow
import tensorflow as tf

# Task 2: Generate input data
x = tf.random.normal([2, 2])
y = tf.random.normal([2, 2])

# Task 3: Use a concrete optimizer (Optimizer is an abstract base class
# and cannot be instantiated directly; SGD implements it)
optimizer = tf.keras.optimizers.SGD(learning_rate=0.01, name='SGD')

print(optimizer)