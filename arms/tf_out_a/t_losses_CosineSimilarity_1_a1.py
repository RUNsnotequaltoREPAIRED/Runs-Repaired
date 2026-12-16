"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.losses.CosineSimilarity
tf.losses.CosineSimilarity(axis=-1, reduction='sum_over_batch_size', name='cosine_similarity')
"""
import tensorflow as tf

input_data = tf.constant([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]], dtype=tf.float32)
label_data = tf.constant([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]], dtype=tf.float32)
loss = tf.losses.CosineSimilarity(axis=(- 1), reduction=tf.losses.Reduction.SUM_OVER_BATCH_SIZE, name='cosine_similarity')
cosine_similarity = loss(label_data, input_data)
print(cosine_similarity)