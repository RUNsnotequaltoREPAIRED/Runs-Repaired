import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow 2.10.0
# Task 2: Generate input data
# Task 3: Call the API tf.keras.metrics.TopKCategoricalAccuracy
# tf.keras.metrics.TopKCategoricalAccuracy(k=5, name='top_k_categorical_accuracy', dtype=None)
y_true = np.random.randint(0, 5, size=(3, 5)).astype(np.float32)
y_pred = np.random.randint(0, 5, size=(3, 5)).astype(np.float32)
acc = tf.keras.metrics.TopKCategoricalAccuracy(k=5, name='top_k_categorical_accuracy', dtype=None)
acc.update_state(y_true, y_pred)