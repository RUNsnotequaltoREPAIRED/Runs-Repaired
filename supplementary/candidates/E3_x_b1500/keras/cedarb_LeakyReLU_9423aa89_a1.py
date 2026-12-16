import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/9423aa891b2797e806c94048102671b63dddf40f.p', 'rb'))

if 'negative_slope' in data and data['negative_slope'] is not None:
    ns = data['negative_slope']
    if isinstance(ns, (int, float, np.integer, np.floating)) and ns < 0:
        data['negative_slope'] = abs(float(ns))

tensorflow.keras.layers.LeakyReLU(**data)