import tensorflow as tf
import numpy as np

'''
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.losses.logcosh
tf.losses.logcosh(y_true,y_pred)
'''
tf.random.set_seed(1)
np.random.seed(1)
y_true = np.random.randint(0, 2, size=(32, 1))
y_pred = np.random.random(size=(32, 1))
loss = tf.losses.logcosh(y_true, y_pred)
print(loss)