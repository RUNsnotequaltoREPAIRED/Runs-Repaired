import numpy as np
import tensorflow as tf

y_true = np.array([[0, 1, 0], [0, 0, 1]])
y_pred = np.array([[0.1, 0.9, 0.8], [0.05, 0.95, 0]])
precision_at_recall = tf.keras.metrics.PrecisionAtRecall(0.4)
precision_at_recall.update_state(y_true, y_pred)
precision_at_recall.reset_state()
precision_at_recall.update_state(y_true, y_pred)