import tensorflow as tf
import numpy as np

labels = np.array([1, -1, 1, 1, -1, 1, -1, -1, 1, 1])
predictions = np.array([1, 1, 1, 1, 0, 1, 0, 0, 1, 1])
hinge = tf.metrics.Hinge(name='hinge', dtype=None)
result = hinge(labels, predictions)
print(result)