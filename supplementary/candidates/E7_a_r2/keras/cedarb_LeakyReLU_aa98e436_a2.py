import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/aa98e4362e9d2e085169d39b1fb8c55d8b2cc9d6.p', 'rb'))

# Handle deprecated 'alpha' argument by mapping it to 'negative_slope'
if 'alpha' in data:
    alpha = data.pop('alpha')
    if 'negative_slope' not in data:
        data['negative_slope'] = alpha

# Sanitize 'negative_slope': must be a finite, non-negative float
slope = data.get('negative_slope')
if slope is None:
    slope = 0.3
else:
    try:
        slope = float(slope)
    except (TypeError, ValueError):
        slope = 0.3
    if not np.isfinite(slope):
        slope = 0.3
    elif slope < 0:
        slope = abs(slope)
data['negative_slope'] = slope

tensorflow.keras.layers.LeakyReLU(**data)