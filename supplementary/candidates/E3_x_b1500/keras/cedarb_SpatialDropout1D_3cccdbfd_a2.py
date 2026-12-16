import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/3cccdbfd45b71bec03c0d280e86dc7ac2f489e60.p', 'rb'))
if 'rate' in data:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.5
    if not np.isfinite(rate):
        rate = 0.5
    else:
        rate = min(max(rate, 0.0), 1.0)
    data['rate'] = rate
tensorflow.keras.layers.SpatialDropout1D(**data)