import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/68f8dfb6cea3781269e16b61db008eac02ed53e8.p', 'rb'))

# Map deprecated 'alpha' argument to 'negative_slope'
if 'alpha' in data and 'negative_slope' not in data:
    data['negative_slope'] = data.pop('alpha')

# Sanitize negative_slope: must be a non-None, non-negative float
slope = data.get('negative_slope', 0.3)
if slope is None:
    slope = 0.3
elif isinstance(slope, (int, float, np.floating)) and float(slope) < 0:
    slope = abs(float(slope))
data['negative_slope'] = float(slope)

tensorflow.keras.layers.LeakyReLU(**data)