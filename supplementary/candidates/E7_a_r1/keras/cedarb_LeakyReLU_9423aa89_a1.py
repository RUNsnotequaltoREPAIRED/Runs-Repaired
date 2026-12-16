import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/9423aa891b2797e806c94048102671b63dddf40f.p', 'rb'))

if 'negative_slope' in data and data['negative_slope'] is not None:
    try:
        val = float(data['negative_slope'])
        if np.isnan(val) or val < 0.0:
            data['negative_slope'] = abs(val)
    except (TypeError, ValueError):
        data['negative_slope'] = 0.3

tensorflow.keras.layers.LeakyReLU(**data)