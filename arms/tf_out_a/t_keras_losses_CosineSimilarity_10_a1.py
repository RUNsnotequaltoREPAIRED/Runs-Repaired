import numpy as np
import tensorflow as tf

input_data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
input_data = tf.convert_to_tensor(input_data, dtype=tf.float32)
cosine_similarity = tf.keras.losses.CosineSimilarity(axis=(-1), reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE, name='cosine_similarity')
cosine_similarity_value = cosine_similarity(input_data, input_data)
print(cosine_similarity_value.numpy())