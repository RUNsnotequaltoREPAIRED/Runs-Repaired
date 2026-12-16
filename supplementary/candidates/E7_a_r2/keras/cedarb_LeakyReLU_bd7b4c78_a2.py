```python
import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/bd7b4c78cbe641aca3fb2ba89dae80f47c2e652f.p', 'rb'))

# Convert deprecated 'alpha' argument to 'negative_slope'
if 'alpha' in data:
    alpha = data.pop('alpha')
    data.setdefault('negative_slope', alpha)

# Sanitize 'negative_slope': must be a non-negative finite float
if 'negative_slope' in data:
    val = data['negative_slope']
    if val is None:
        data.pop('negative_slope')
    else:
        val = float(val)
        if not np.isfinite(val):
            data.pop('negative_slope')
        elif val < 0:
            data['negative_slope'] = 0.0