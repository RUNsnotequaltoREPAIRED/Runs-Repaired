import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/68f8dfb6cea3781269e16b61db008eac02ed53e8.p', 'rb'))

# Normalize argument names: older Keras used 'alpha', newer uses 'negative_slope'
if 'alpha' in data:
    alpha_value = data.pop('alpha')
    data.setdefault('negative_slope', alpha_value)

# LeakyReLU requires a non-negative float slope; clamp invalid values
slope = data.get('negative_slope', 0.0)
if slope is None or (isinstance(slope, (int, float, np.floating, np.integer)) and float(slope) < 0.0):
    slope = 0.0
data['negative_slope'] = float(slope)

tensorflow.keras.layers.LeakyReLU(**data)