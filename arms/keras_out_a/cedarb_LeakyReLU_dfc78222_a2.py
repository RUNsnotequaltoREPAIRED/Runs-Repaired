import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/dfc78222ae1a4901fcb8d33b7f446daa3415a9ed.p', 'rb'))

# Normalize deprecated 'alpha' key to 'negative_slope'
if 'alpha' in data and 'negative_slope' not in data:
    data['negative_slope'] = data.pop('alpha')

# Ensure negative_slope is a valid non-negative float
slope = data.get('negative_slope', None)
if slope is None:
    slope = 0.3
elif not isinstance(slope, (int, float, np.integer, np.floating)):
    slope = 0.3
else:
    slope = float(slope)
    if slope < 0:
        slope = abs(slope)

data['negative_slope'] = slope

tensorflow.keras.layers.LeakyReLU(**data)