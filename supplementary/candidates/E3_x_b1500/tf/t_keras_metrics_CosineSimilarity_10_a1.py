import tensorflow as tf

x = tf.constant([[1, 2], [3, 4]], dtype=tf.float32)
y = tf.constant([[5, 6], [7, 8]], dtype=tf.float32)
cosine_similarity = tf.keras.metrics.CosineSimilarity(
    name='cosine_similarity', dtype=tf.float32, axis=-1
)
cosine_similarity.update_state(x, y)
print(cosine_similarity.result())