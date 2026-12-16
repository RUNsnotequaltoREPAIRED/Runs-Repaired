"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.losses.SparseCategoricalCrossentropy
"""
import tensorflow as tf

y_true = tf.constant([1, 2, 3, 4])
y_pred = tf.constant([[0.1, 0.2, 0.3, 0.4], [0.2, 0.2, 0.2, 0.4], [0.2, 0.2, 0.2, 0.4], [0.2, 0.2, 0.2, 0.4]])
loss = tf.losses.SparseCategoricalCrossentropy(from_logits=False, reduction='sum_over_batch_size', name='sparse_categorical_crossentropy')
print(loss(y_true, y_pred))