"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.activations.relu
tf.keras.activations.relu(x,alpha=0.0,max_value=None,threshold=0.0)
"""
import numpy as np
import tensorflow as tf

x = np.array([(- 1.0), 2.0, (- 3.0), 4.0])
y = tf.keras.activations.relu(x)
y = tf.keras.activations.relu(x)
y = tf.keras.activations.relu(x, max_value=3)
y = tf.keras.activations.relu(x, threshold=0.4)