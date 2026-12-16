"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.mean_absolute_error
tf.keras.losses.mean_absolute_error(y_true,y_pred)
"""
y_true = tf.constant([1, 1, 0, 0])
y_pred = tf.constant([0.8, 0.9, 0.2, 0.1])
loss = tf.keras.losses.MeanAbsoluteError()(y_true, y_pred)
'\nTask 1: import TensorFlow 2.10.0\nTask 2: Generate input data\nTask 3: Call the API tf.keras.losses.mean_squared_error\ntf.keras.losses.mean_squared_error(y_true,y_pred)\n'