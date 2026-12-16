import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/f90ea49bc81a31a9f4acdbbfc7124b9585f4d68c.p', 'rb'))

# Map deprecated 'alpha' argument to 'negative_slope'
if 'alpha' in data:
    alpha = data.pop('alpha')
    data.setdefault('negative_slope', alpha)

# Sanitize 'negative_slope': must be a finite, non-negative float
slope = data.get('negative_slope', None)
try:
    slope = float(slope)
except (TypeError, ValueError):
    slope = 0.3
if (not np.isfinite(slope)) or slope < 0:
    slope = 0.3
data['negative_slope'] = slope

tensorflow.keras.layers.LeakyReLU(**data)