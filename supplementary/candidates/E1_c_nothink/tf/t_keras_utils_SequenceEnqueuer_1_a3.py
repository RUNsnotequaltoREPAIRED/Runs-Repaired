import numpy as np
import tensorflow as tf

input_data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
target_data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
sequence = tf.data.Dataset.from_tensor_slices((input_data, target_data))
sequence = sequence.batch(2)
enqueuer = tf.keras.utils.OrderedEnqueuer(sequence, use_multiprocessing=False)