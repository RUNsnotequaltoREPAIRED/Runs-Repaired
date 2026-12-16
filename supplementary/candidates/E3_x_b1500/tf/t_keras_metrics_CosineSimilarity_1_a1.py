import numpy as np
import tensorflow as tf

x = np.array([[1, 0], [0, 1]], dtype=np.float32)
y = np.array([[1, 0], [0, 1]], dtype=np.float32)
cosine_similarity = tf.keras.metrics.CosineSimilarity(axis=(- 1))
cosine_similarity.update_state(x, y)
cosine_similarity.reset_state()