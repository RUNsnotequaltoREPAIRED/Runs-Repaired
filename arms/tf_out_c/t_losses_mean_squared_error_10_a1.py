"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.mean_squared_error
tf.losses.mean_squared_error(y_true,y_pred)
"""
y_true = tf.constant([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
y_pred = tf.constant([2, 2, 2, 2, 2, 2, 2, 2, 2, 2])
loss = tf.losses.MeanSquaredError()(y_true, y_pred)