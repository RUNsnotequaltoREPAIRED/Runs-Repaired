import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a5ddc689419c9578ae64091e294e140853a095df.p', 'rb'))
if 'rate' in data:
    try:
        r = float(data['rate'])
    except (TypeError, ValueError):
        r = 0.5
    if not np.isfinite(r) or r < 0.0 or r >= 1.0:
        r = 0.5
    data['rate'] = r
tensorflow.keras.layers.SpatialDropout1D(**data)