"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.CosineSimilarity
tf.keras.metrics.CosineSimilarity(name='cosine_similarity',dtype=None,axis=-1)
"""
import tensorflow as tf
x = tf.constant([[1.0, 2.0], [3.0, 4.0]])
y = tf.constant([[5.0, 6.0], [7.0, 8.0]])
cosine_similarity = tf.keras.metrics.CosineSimilarity(name='cosine_similarity', dtype=None, axis=(- 1))
cosine_similarity.update_state(x, y)
print(cosine_similarity.result().numpy())