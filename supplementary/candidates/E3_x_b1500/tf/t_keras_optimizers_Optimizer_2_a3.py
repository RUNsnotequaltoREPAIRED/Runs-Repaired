'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.optimizers.Optimizer
tf.keras.optimizers.Optimizer(name,gradient_aggregator=None,gradient_transformers=None,**kwargs)
'''
import tensorflow as tf

x = tf.random.normal([2, 2])
y = tf.random.normal([2, 2])
optimizer = tf.keras.optimizers.SGD(name='SGD', learning_rate=0.01)
print(optimizer)