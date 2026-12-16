"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.optimizers.Optimizer
tf.keras.optimizers.Optimizer(name,gradient_aggregator=None,gradient_transformers=None,**kwargs)
"""
import tensorflow as tf
import numpy as np

x_train = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
y_train = np.array([[10.0], [20.0]])
opt = tf.keras.optimizers.Optimizer(learning_rate=0.01, name='sgd')
opt.iterations.assign(10)