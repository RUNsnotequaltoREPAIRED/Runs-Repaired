# Task 1: import TensorFlow 2.10.0
import tensorflow as tf
# Task 2: Generate input data
x = tf.constant([[1, 2], [3, 4]], dtype=tf.float32)
y = tf.constant([[5, 6], [7, 8]], dtype=tf.float32)
# Task 3: Call the API tf.keras.metrics.CosineSimilarity
cosine_similarity = tf.keras.metrics.CosineSimilarity(axis=(- 1))
cosine_similarity.update_state(x, y)