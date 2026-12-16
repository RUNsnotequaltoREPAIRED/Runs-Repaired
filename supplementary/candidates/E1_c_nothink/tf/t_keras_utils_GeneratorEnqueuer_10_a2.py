"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.utils.GeneratorEnqueuer
tf.keras.utils.GeneratorEnqueuer(generator,use_multiprocessing=False,random_seed=None)
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils.data_utils import GeneratorEnqueuer

def generate_input_data():
    for i in range(10):
        yield np.random.rand(5, 5)

generator = generate_input_data()
enqueuer = GeneratorEnqueuer(generator, use_multiprocessing=False, random_seed=None)
enqueuer.start(workers=1, max_queue_size=1)
data = enqueuer.get()
print(data)