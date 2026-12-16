import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
# Task 3: Call the API tf.keras.losses.MeanAbsolutePercentageError
y_true = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
y_pred = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print(tf.keras.losses.MeanAbsolutePercentageError()(y_true, y_pred))