```python
"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.callbacks.BaseLogger
tf.keras.callbacks.BaseLogger(stateful_metrics=None)
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf

# Task 2: Generate input data
x_train = np.random.random((1000, 32))
y_train = np.random.random((1000, 10))
x_val = np.random.random((200, 32))
y_val = np.random.random((200, 10))
x_test = np.random.random((200, 32))
y_test = np.random.random((200, 10))

# Task 3: Call the API tf.keras.callbacks.BaseLogger
logger = tf.keras.callbacks.BaseLogger(stateful_metrics=None)

model = tf