import pickle
import inspect
import numpy as np
import tensorflow

path = 'tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/34a328391fa6146dbad45866859bef388185bca4.p'
data = pickle.load(open(path, 'rb'))

data.pop('time_major', None)

valid_params = inspect.signature(tensorflow.keras.layers.GRU.__init__).parameters
data = {k: v for k, v in data.items() if k in valid_params}

tensorflow.keras.layers.GRU(**data)