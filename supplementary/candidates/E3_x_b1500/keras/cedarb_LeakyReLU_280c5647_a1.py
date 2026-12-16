import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/280c56473a186043e55644827fe1e06a187db8a8.p', 'rb'))

if 'negative_slope' in data:
    negative_slope = data['negative_slope']
    if negative_slope is None:
        negative_slope = 0.3
    else:
        negative_slope = float(abs(negative_slope))
    data['negative_slope'] = negative_slope

tensorflow.keras.layers.LeakyReLU(**data)