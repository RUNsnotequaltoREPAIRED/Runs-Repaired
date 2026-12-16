import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
# Task 3: Call the API tf.keras.metrics.mean_absolute_error

y_true = tf.constant([0, 1, 1, 0, 0, 1], dtype=tf.float32)
y_pred = tf.constant([1, 1, 0, 0, 1, 0], dtype=tf.float32)
mae = tf.keras.losses.mean_absolute_error(y_true, y_pred)
print(mae)