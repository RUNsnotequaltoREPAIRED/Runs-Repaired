import tensorflow as tf
import numpy as np

x = tf.random.normal([2, 2])
optimizer = tf.optimizers.Optimizer(learning_rate=0.01, name='SGD')