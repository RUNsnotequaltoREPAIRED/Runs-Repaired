import numpy as np
import tensorflow as tf

'''
Task 1: import TensorFlow 2.19
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.mean_squared_logarithmic_error
tf.keras.losses.mean_squared_logarithmic_error(y_true,y_pred)
'''
y_true = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
y_pred = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1])
loss = tf.keras.losses.MeanSquaredLogarithmicError()(y_true, y_pred)
print(loss)