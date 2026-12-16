import tensorflow as tf

# Task 1: import TensorFlow

# Task 2: Generate input data
y_true = tf.random.uniform([4, 10], dtype=tf.float32)
y_pred = tf.random.uniform([4, 10], dtype=tf.float32)

# Task 3: Call the API for KL divergence
# tf.metrics.kl_divergence was removed; use tf.keras.losses.kl_divergence
loss = tf.keras.losses.kl_divergence(y_true, y_pred)
print("kl_divergence:", loss)

# Task 4: Call the API tf.metrics.mean_squared_error
loss = tf.metrics.mean_squared_error(y_true, y_pred)
print("mean_squared_error:", loss)