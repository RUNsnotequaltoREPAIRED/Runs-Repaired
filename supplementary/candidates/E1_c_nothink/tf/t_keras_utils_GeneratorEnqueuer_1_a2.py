"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.utils.GeneratorEnqueuer
tf.keras.utils.GeneratorEnqueuer(generator,use_multiprocessing=False,random_seed=None)
"""
import numpy as np
import tensorflow as tf
from tensorflow.python.keras.utils.data_utils import GeneratorEnqueuer

def generator():
    while True:
        yield np.random.rand(3, 3)

gen = generator()
enqueuer = GeneratorEnqueuer(gen)
enqueuer.start(workers=1, max_queue_size=10)
data = enqueuer.get()