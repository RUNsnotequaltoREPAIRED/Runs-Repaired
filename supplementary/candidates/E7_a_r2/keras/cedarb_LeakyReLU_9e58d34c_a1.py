import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/9e58d34cf19486fba66d6529fe2b00d4b8c836ec.p', 'rb'))
if 'negative_slope' in data:
    slope = data['negative_slope']
    if slope is None:
        data['negative_slope'] = 0.01
    else:
        slope = float(slope)
        if slope < 0:
            slope = abs(slope)
        if np.isinf(slope) or np.isnan(slope) or slope > 1e37:
            slope = 0.01
        data['negative_slope'] = slope
tensorflow.keras.layers.LeakyReLU(**data)