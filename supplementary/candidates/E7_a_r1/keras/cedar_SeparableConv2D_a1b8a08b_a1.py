import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SeparableConv2D/a1b8a08b42f3cef54fc90e40464e6626160c6659.p', 'rb'))
if 'filters' in data and (not isinstance(data['filters'], int) or data['filters'] < 1):
    data['filters'] = 1
tensorflow.keras.layers.SeparableConv2D(**data)