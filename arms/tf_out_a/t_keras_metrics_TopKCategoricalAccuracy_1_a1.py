import numpy as np
import tensorflow as tf

y_true = np.random.randint(0, 5, size=(3, 5)).astype(np.float32)
y_pred = np.random.randint(0, 5, size=(3, 5)).astype(np.float32)
acc = tf.keras.metrics.TopKCategoricalAccuracy(k=5, name='top_k_categorical_accuracy', dtype=None)
acc.update_state(y_true, y_pred)