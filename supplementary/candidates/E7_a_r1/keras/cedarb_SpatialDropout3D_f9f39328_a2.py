```python
import pickle
import numpy as np
import tensorflow

data = pickle.load(
    open(
        './tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/f9f39328d027e57ac44b0ffb37e1d87945c00d2e.p',
        'rb',
    )
)

# Sanitize the `rate` argument: SpatialDropout3D requires a float in [0, 1).
if 'rate' in data:
    _rate = data['rate']
    _valid = (
        isinstance(_rate, (int, float, np.integer, np.floating))
        and not isinstance(_rate, bool)
        and (0 <= _rate < 1)
    )
    if not _valid:
        data['rate'] = 0