"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.SparseCategoricalCrossentropy
tf.losses.SparseCategoricalCrossentropy(from_logits=False,reduction=losses_utils.ReductionV2.AUTO,name='sparse_categorical_crossentropy')
"""
y_true = tf.constant([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y_pred = tf.constant([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=tf.float32)
loss = tf.losses.SparseCategoricalCrossentropy(from_logits=False, name='sparse_categorical_crossentropy')