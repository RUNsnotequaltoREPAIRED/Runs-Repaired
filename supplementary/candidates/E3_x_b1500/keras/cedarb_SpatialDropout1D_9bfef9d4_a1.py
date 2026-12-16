import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/9bfef9d4e8cfd8580e712aaf71f54bc5b6f57c3c.p', 'rb'))

# Fix: 'rate' may be a numpy array (or other sequence), which cannot be used
# directly in the scalar comparison `0 <= rate <= 1` inside the layer.
# Reduce it to a valid scalar float in [0, 1] before constructing the layer.
if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (np.ndarray, list, tuple)):
        vals = np.asarray(rate, dtype=float).ravel()
        rate = float(vals[0]) if vals.size > 0 else 0.0
    else:
        rate = float(rate)
    # Ensure the scalar rate lies within the valid range [0, 1]
    if not (0.0 <= rate <= 1.0):
        rate = min(max(rate, 0.0), 1.0)
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)