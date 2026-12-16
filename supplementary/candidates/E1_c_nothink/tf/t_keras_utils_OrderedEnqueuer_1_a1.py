# Task 1: import TensorFlow 2.10.0
import tensorflow as tf
import numpy as np

# Task 2: Generate input data
input_data = np.arange(10)

# Task 3: Call the API tf.keras.utils.OrderedEnqueuer
# Deprecated alias; use keras.utils.sequence.OrderedEnqueuer as suggested by Keras 3
from keras.utils.sequence import OrderedEnqueuer

def gen():
    yield from iter(input_data)

input_data_generator = OrderedEnqueuer(gen(), use_multiprocessing=False, shuffle=False)
input_data_generator.start(workers=1, max_queue_size=1)
input_data_generator.get()
input_data_generator.stop()