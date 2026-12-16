"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.utils.OrderedEnqueuer
tf.keras.utils.OrderedEnqueuer(sequence,use_multiprocessing=False,shuffle=False)
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils.data_utils import OrderedEnqueuer

input_data = np.arange(10)
input_data_generator = OrderedEnqueuer(input_data, use_multiprocessing=False, shuffle=False)
input_data_generator.start(workers=1, max_queue_size=1)
input_data_generator.get()
input_data_generator.stop()