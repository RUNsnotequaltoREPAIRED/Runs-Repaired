import tensorflow as tf
import numpy as np

# Task 1: import TensorFlow
# Task 2: Generate input data
# Task 3: Call the API tf.keras.utils.OrderedEnqueuer
dataset = tf.data.Dataset.from_tensor_slices(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
data_loader = tf.keras.utils.OrderedEnqueuer(iter(dataset), use_multiprocessing=False)
data_loader.start(workers=1, max_queue_size=15)
data = data_loader.get()