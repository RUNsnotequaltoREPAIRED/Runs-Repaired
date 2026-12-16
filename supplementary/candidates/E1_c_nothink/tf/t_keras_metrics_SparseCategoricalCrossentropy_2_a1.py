import numpy as np
import tensorflow as tf

logits = np.array([[1, 2, 3, 4], [2, 4, 6, 8], [3, 6, 9, 12]])
labels = np.array([2, 2, 2])
sparse_categorical_crossentropy = tf.keras.metrics.SparseCategoricalCrossentropy()
sparse_categorical_crossentropy.update_state(labels, tf.convert_to_tensor(logits, dtype=tf.float32))