import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.MaxPool1D/d611913b8ded628484120029f07a0b83e7750c37.p', 'rb'))
if 'strides' in data and not isinstance(data['strides'], int):
    data['strides'] = 1
if 'strides' in data and (not isinstance(data['strides'], int) or data['strides'] < 1):
    data['strides'] = 1
tensorflow.keras.layers.MaxPool1D(**data)