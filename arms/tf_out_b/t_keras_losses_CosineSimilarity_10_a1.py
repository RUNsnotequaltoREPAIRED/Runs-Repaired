"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.CosineSimilarity
tf.keras.losses.CosineSimilarity(axis=-1,reduction=losses_utils.ReductionV2.AUTO,name='cosine_similarity')
"""
input_data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
input_data = tf.convert_to_tensor(input_data, dtype=tf.float32)
cosine_similarity = tf.keras.losses.CosineSimilarity(axis=-1, name='cosine_similarity')
cosine_similarity_value = cosine_similarity(input_data, input_data)