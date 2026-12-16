"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.optimizers.Optimizer
tf.optimizers.Optimizer(name,gradient_aggregator=None,gradient_transformers=None,**kwargs)
"""
import tensorflow as tf

x = tf.random.normal([2, 2])
optimizer = tf.optimizers.Optimizer(learning_rate=0.01, name='SGD')