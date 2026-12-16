import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/2820b64cd447cc08b1b5cccd923225e42dc2f967.p', 'rb'))

if 'negative_slope' in data and data['negative_slope'] is not None:
    slope = float(data['negative_slope'])
    if slope < 0:
        slope = abs(slope)
    data['negative_slope'] = slope
else:
    data['negative_slope'] = 0.3

tensorflow.keras.layers.LeakyReLU(**data)