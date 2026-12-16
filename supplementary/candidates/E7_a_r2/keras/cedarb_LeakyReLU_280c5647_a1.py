import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/280c56473a186043e55644827fe1e06a187db8a8.p', 'rb'))

if 'negative_slope' in data and data['negative_slope'] is not None:
    ns = data['negative_slope']
    if not isinstance(ns, (int, float, np.integer, np.floating)) or np.isnan(ns) or ns < 0:
        data['negative_slope'] = 0.0

tensorflow.keras.layers.LeakyReLU(**data)