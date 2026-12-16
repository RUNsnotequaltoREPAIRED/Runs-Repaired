import numpy as np
import tensorflow as tf

input_data = np.array([np.array([1, 2, 3], dtype=object),
                       np.array([4, 5], dtype=object),
                       np.array([6, 7, 8, 9], dtype=object)], dtype=object)
row_splits = tf.io.RaggedFeature.RowSplits(input_data)