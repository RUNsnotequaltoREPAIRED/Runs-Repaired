'''
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Compute mean squared error
tf.keras.losses.mean_squared_error(y_true, y_pred)
'''
import tensorflow as tf

input_data = tf.random.normal(shape=(2, 3))
y_true = tf.constant([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
y_pred = tf.constant([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
mse = tf.keras.losses.mean_squared_error(y_true, y_pred)
print(mse)