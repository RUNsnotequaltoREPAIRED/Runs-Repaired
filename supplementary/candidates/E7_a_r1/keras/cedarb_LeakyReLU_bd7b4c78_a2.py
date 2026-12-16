import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/bd7b4c78cbe641aca3fb2ba89dae80f47c2e652f.p', 'rb'))

# Map deprecated 'alpha' argument to 'negative_slope'
if 'alpha' in data:
    alpha = data.pop('alpha')
    if 'negative_slope' not in data:
        data['negative_slope'] = alpha

# Sanitize negative_slope: must be a non-negative, non-NaN float
slope = data.get('negative_slope', 0.3)
if slope is None or not isinstance(slope, (int, float, np.integer, np.floating)) or np.isnan(slope):
    slope = 0.3
elif slope < 0:
    slope = abs(float(slope))
else:
    slope = float(slope)
data['negative_slope'] = slope

tensorflow.keras.layers.LeakyReLU(**data)