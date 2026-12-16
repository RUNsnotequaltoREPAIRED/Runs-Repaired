import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/aa98e4362e9d2e085169d39b1fb8c55d8b2cc9d6.p', 'rb'))

if 'negative_slope' in data and data['negative_slope'] is not None:
    slope = float(data['negative_slope'])
    if slope < 0 or np.isnan(slope) or np.isinf(slope):
        slope = abs(slope)
        if np.isinf(slope) or np.isnan(slope):
            slope = 0.3
        else:
            slope = slope % 1e308
            if np.isinf(slope) or slope < 0:
                slope = 0.3
    data['negative_slope'] = slope
else:
    data['negative_slope'] = 0.3

tensorflow.keras.layers.LeakyReLU(**data)