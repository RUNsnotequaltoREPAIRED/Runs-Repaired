import tensorflow as tf

input_1 = tf.constant([[1, 2, 3], [4, 5, 6]], dtype=tf.float32)
input_2 = tf.constant([[1, 2, 3], [4, 5, 6]], dtype=tf.float32)
cosine_similarity = tf.losses.CosineSimilarity(
    axis=-1,
    reduction=tf.losses.Reduction.SUM_OVER_BATCH_SIZE,
    name='cosine_similarity'
)
print(cosine_similarity(input_1, input_2))