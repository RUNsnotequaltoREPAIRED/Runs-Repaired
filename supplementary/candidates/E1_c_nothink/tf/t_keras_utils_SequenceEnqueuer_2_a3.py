"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.utils.SequenceEnqueuer
tf.keras.utils.SequenceEnqueuer(sequence,use_multiprocessing=False)
"""
import numpy as np
import tensorflow as tf
from tensorflow.python.keras.utils.data_utils import SequenceEnqueuer


class MyData(tf.keras.utils.Sequence):

    def __init__(self, batch_size):
        self.batch_size = batch_size
        self.data = np.random.randint(0, 100, size=(100, 2))
        self.labels = np.random.randint(0, 2, size=(100, 1))

    def __len__(self):
        return (len(self.data) // self.batch_size)

    def __getitem__(self, idx):
        return (self.data[(idx * self.batch_size):((idx + 1) * self.batch_size)], self.labels[(idx * self.batch_size):((idx + 1) * self.batch_size)])


data = MyData(batch_size=32)
enqueuer = SequenceEnqueuer(data, use_multiprocessing=False)
enqueuer.start(workers=1, max_queue_size=1)