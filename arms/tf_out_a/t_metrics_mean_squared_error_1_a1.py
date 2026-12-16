import tensorflow as tf

print(tf.__version__)

# Task 2: Generate input data
y_true = tf.constant([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y_pred = tf.constant([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

# Task 3: Call the API tf.metrics.mean_squared_error(y_true, y_pred)
mse = tf.keras.losses.mean_squared_error(y_true, y_pred)
print(mse)

# Task 3: Call the API tf.metrics.mean_absolute_error(y_true, y_pred)
mae = tf.keras.losses.mean_absolute_error(y_true, y_pred)
print(mae)