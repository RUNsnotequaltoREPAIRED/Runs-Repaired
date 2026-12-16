import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling2D/ad2e79462982ccee63b51d2843180c28fc081838.p', 'rb'))
if isinstance(data, dict):
    data.setdefault('pool_size', (2, 2))
else:
    data = dict(data)
    data.setdefault('pool_size', (2, 2))
tensorflow.keras.layers.AveragePooling2D(**data)