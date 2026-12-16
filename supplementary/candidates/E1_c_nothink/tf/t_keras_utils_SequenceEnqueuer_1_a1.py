'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.utils.SequenceEnqueuer
tf.keras.utils.SequenceEnqueuer(sequence,use_multiprocessing=False)
'''
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils.data_utils import SequenceEnqueuer

input_data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
target_data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
sequence = tf.data.Dataset.from_tensor_slices((input_data, target_data))
sequence = sequence.batch(2)
enqueuer = SequenceEnqueuer(sequence, use_multiprocessing=False)