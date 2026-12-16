import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/fbd40ab088ba073bc07d3f0f9d1b83f12c6e709e.p', 'rb'))
if 'alpha' in data:
    data['alpha'] = abs(data['alpha'])
if 'negative_slope' in data:
    data['negative_slope'] = abs(data['negative_slope'])
tensorflow.keras.layers.LeakyReLU(**data)