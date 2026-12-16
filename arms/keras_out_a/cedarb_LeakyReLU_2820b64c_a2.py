import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/2820b64cd447cc08b1b5cccd923225e42dc2f967.p', 'rb'))

# Normalize deprecated 'alpha' key to 'negative_slope'
if 'alpha' in data:
    value = data.pop('alpha')
    if 'negative_slope' not in data:
        data['negative_slope'] = value

# Sanitize invalid negative_slope values (must be a non-negative float)
if 'negative_slope' in data:
    slope = data['negative_slope']
    if slope is None or (isinstance(slope, (int, float, np.floating)) and not np.isfinite(slope)):
        data['negative_slope'] = 0.3
    else:
        slope = float(slope)
        if slope < 0:
            slope = abs(slope)
        data['negative_slope'] = slope

tensorflow.keras.layers.LeakyReLU(**data)