import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
# Task 3: Call the API tf.keras.losses.logcosh
y_true = tf.constant([[0.0], [1.0], [2.0], [3.0], [4.0]], dtype=tf.float32)
y_pred = tf.constant([[0.0], [1.0], [2.0], [3.0], [4.0]], dtype=tf.float32)
loss = tf.keras.losses.logcosh(y_true, y_pred)
print(loss)