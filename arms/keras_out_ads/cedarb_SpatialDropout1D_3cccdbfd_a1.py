import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/3cccdbfd45b71bec03c0d280e86dc7ac2f489e60.p', 'rb'))

if isinstance(data, dict):
    rate = data.get('rate', 0.5)
    try:
        rate = float(rate)
        if not np.isfinite(rate):
            rate = 0.5
        else:
            rate = float(np.clip(rate, 0.0, 1.0))
    except (TypeError, ValueError):
        rate = 0.5
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)