import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.MaxPool1D/d611913b8ded628484120029f07a0b83e7750c37.p', 'rb'))
if 'strides' in data:
    if isinstance(data['strides'], int) and data['strides'] < 1:
        data['strides'] = 1
    elif isinstance(data['strides'], (tuple, list)):
        data['strides'] = tuple(max(1, s) if isinstance(s, int) else s for s in data['strides'])
tensorflow.keras.layers.MaxPool1D(**data)