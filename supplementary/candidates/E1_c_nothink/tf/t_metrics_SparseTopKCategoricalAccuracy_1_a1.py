import numpy as np
import tensorflow as tf

num_classes = 10
y_true = np.random.randint(0, num_classes, size=(4,)).astype(np.int64)
y_pred = np.random.random((4, num_classes)).astype(np.float32)
accuracy = tf.metrics.SparseTopKCategoricalAccuracy(k=5, name='sparse_top_k_categorical_accuracy', dtype=None)
update_op = accuracy.update_state(y_true, y_pred)