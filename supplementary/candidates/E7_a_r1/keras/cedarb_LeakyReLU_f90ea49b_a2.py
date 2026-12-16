import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/f90ea49bc81a31a9f4acdbbfc7124b9585f4d68c.p', 'rb'))

# 'alpha' is deprecated; map it to 'negative_slope'
if 'alpha' in data:
    alpha = data.pop('alpha')
    data.setdefault('negative_slope', alpha)

# Sanitize the slope: it must be a non-negative float
slope = data.get('negative_slope', None)
if slope is None or (isinstance(slope, (int, float, np.floating, np.integer)) and slope < 0):
    data['negative_slope'] = 0.3

tensorflow.keras.layers.LeakyReLU(**data)