import tensorflow as tf

# Task 1: import TensorFlow 2.19
# Task 2: Generate input data
# Task 3: Call the API tf.keras.losses.MeanSquaredError
y_true = tf.constant([1.0, 2.0, 3.0, 4.0])
y_pred = tf.constant([1.0, 2.0, 3.0, 4.0])
loss = tf.keras.losses.MeanSquaredError(reduction=None)(y_true, y_pred)
print(loss)