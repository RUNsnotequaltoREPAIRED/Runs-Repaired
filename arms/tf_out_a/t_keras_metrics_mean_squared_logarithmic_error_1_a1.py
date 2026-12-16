import tensorflow as tf

'''
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API for mean squared logarithmic error
'''
y_true = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
y_pred = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
loss = tf.keras.losses.mean_squared_logarithmic_error(y_true, y_pred)
print(loss)