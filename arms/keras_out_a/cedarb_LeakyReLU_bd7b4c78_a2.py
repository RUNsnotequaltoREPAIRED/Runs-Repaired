import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/bd7b4c78cbe641aca3fb2ba89dae80f47c2e652f.p', 'rb'))

# Migrate deprecated 'alpha' argument to 'negative_slope'
if 'alpha' in data:
    alpha = data.pop('alpha')
    data.setdefault('negative_slope', alpha)

# LeakyReLU requires a finite, non-negative float for negative_slope
slope = data.get('negative_slope', None)
if slope is None or not np.isfinite(slope) or slope < 0:
    slope = 0.3
data['negative_slope'] = float(slope)

tensorflow.keras.layers.LeakyReLU(**data)