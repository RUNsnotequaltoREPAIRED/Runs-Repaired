"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.CosineSimilarity
tf.losses.CosineSimilarity(axis=-1,reduction=losses_utils.ReductionV2.AUTO,name='cosine_similarity')
"""
input_1 = tf.constant([[1, 2, 3], [4, 5, 6]], dtype=tf.float32)
input_2 = tf.constant([[1, 2, 3], [4, 5, 6]], dtype=tf.float32)
cosine_similarity = tf.losses.CosineSimilarity(axis=-1, name='cosine_similarity')