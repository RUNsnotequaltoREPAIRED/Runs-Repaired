import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/fbd40ab088ba073bc07d3f0f9d1b83f12c6e709e.p', 'rb'))
if 'negative_slope' in data and data['negative_slope'] is not None:
    if data['negative_slope'] < 0:
        data['negative_slope'] = abs(float(data['negative_slope']))
    else:
        data['negative_slope'] = float(data['negative_slope'])
tensorflow.keras.layers.LeakyReLU(**data)