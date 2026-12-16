```python
import tensorflow as tf
import numpy as np

"\nTask 1: import TensorFlow 2.10.0\nTask 2: Generate input data\nTask 3: Call the API tf.metrics.SparseTopKCategoricalAccuracy\ntf.metrics.SparseTopKCategoricalAccuracy(k=5,name='sparse_top_k_categorical_accuracy',dtype=None)\n"
num_classes = 10
y_true = np.random.randint(0, num_classes, size=(4,))
y_pred = np.random.random((4, num_classes)).astype