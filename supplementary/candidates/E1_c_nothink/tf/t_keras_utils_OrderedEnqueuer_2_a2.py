import tensorflow as tf
import numpy as np
'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.utils.OrderedEnqueuer
tf.keras.utils.OrderedEnqueuer(sequence,use_multiprocessing=False,shuffle=False)
'''
dataset = tf.data.Dataset.from_tensor_slices(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
data_loader = tf.keras.utils.legacy.OrderedEnqueuer(dataset, use_multiprocessing=False)
data_loader.start(workers=1, max_queue_size=15)
data = data_loader.get()