import numpy as np
import tensorflow as tf
x = tf.constant([[1, 0], [0, 1]], dtype=tf.float32)
y = tf.constant([[1, 0], [0, 1]], dtype=tf.float32)
cosine_similarity = tf.keras.metrics.CosineSimilarity(axis=(- 1))
cosine_similarity.update_state(x, y)
cosine_similarity.reset_states()