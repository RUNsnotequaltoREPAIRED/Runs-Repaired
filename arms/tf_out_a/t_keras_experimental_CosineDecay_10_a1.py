import tensorflow as tf
import numpy as np

'''
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.optimizers.schedules.CosineDecay
tf.keras.optimizers.schedules.CosineDecay(initial_learning_rate, decay_steps, alpha=0.0, name=None)
'''
initial_learning_rate = 0.1
decay_steps = 100
data = np.random.random((1000, 32))
labels = np.random.random((1000, 10))
lr_schedule = tf.keras.optimizers.schedules.CosineDecay(initial_learning_rate, decay_steps)
model = tf.keras.models.Sequential([tf.keras.layers.Dense(10, activation=tf.nn.relu, input_shape=(32,)), tf.keras.layers.Dense(10, activation=tf.nn.relu), tf.keras.layers.Dense(10)])