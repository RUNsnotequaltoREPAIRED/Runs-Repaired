import tensorflow as tf

"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.CosineSimilarity
tf.keras.losses.CosineSimilarity(axis=-1, reduction='sum_over_batch_size', name='cosine_similarity')
"""

print(tf.__version__)

# Task 2: Generate input data
input_data = tf.constant([[1, 2, 3], [4, 5, 6]], dtype=tf.float32)
target_data = tf.constant([[1, 0, 0], [0, 1, 0]], dtype=tf.float32)

# Task 3: Call the API tf.keras.losses.CosineSimilarity
cosine_similarity = tf.keras.losses.CosineSimilarity(
    axis=-1,
    reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE,
    name='cosine_similarity'
)

loss = cosine_similarity(target_data, input_data)
print(loss.numpy())