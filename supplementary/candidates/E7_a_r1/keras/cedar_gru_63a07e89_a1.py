import pickle
import numpy as np
import tensorflow
import inspect

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/63a07e895d063cf5bd9310eb9e0a566bb03d1d95.p', 'rb'))

data.pop('time_major', None)

valid_params = set(inspect.signature(tensorflow.keras.layers.GRU.__init__).parameters)
filtered_data = {k: v for k, v in data.items() if k in valid_params}

tensorflow.keras.layers.GRU(**filtered_data)