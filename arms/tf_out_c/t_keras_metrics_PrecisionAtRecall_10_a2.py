"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.metrics.PrecisionAtRecall
tf.keras.metrics.PrecisionAtRecall(recall,num_thresholds=200,class_id=None,name=None,dtype=None)
"""
import tensorflow as tf
import numpy as np

y_true = np.array([[0, 1, 0], [0, 0, 1]])
y_pred = np.array([[0.1, 0.9, 0.8], [0.05, 0.95, 0]])
precision_at_recall = tf.keras.metrics.PrecisionAtRecall(0.4)
precision_at_recall.update_state(y_true, y_pred)
precision_at_recall.reset_state()
precision_at_recall.update_state(y_true, y_pred)