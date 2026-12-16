import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Cropping1D/97ba830bb8525d5c0d84c53117719058417407e1.p', 'rb'))
if 'cropping' in data and (not isinstance(data['cropping'], (tuple, list)) or any((not isinstance(v, int)) or v < 0 for v in (data['cropping'] if isinstance(data['cropping'], (tuple, list)) else [data['cropping']]))):
    data['cropping'] = (1, 1)
tensorflow.keras.layers.Cropping1D(**data)