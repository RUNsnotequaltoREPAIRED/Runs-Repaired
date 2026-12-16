import numpy as np
import tensorflow as tf
from keras.utils import GeneratorEnqueuer

def generator():
    while True:
        yield np.random.rand(3, 3)

gen = generator()
enqueuer = GeneratorEnqueuer(gen, use_multiprocessing=False, random_seed=None)
enqueuer.start(workers=1, max_queue_size=10)
data = enqueuer.get()

print(data.shape)