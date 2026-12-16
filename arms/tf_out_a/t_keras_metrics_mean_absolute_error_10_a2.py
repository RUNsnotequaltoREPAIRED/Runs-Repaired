'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.mean_absolute_error
tf.keras.metrics.mean_absolute_error(y_true,y_pred)
'''
import tensorflow as tf

y_true = [0, 1, 1, 0, 0, 1]
y_pred = [1, 1, 0, 0, 1, 0]
mae = tf.keras.metrics.MeanAbsoluteError()(y_true, y_pred)
print(mae)