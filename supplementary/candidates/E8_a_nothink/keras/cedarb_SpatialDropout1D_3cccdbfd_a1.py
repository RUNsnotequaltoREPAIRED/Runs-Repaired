import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/3cccdbfd45b71bec03c0d280e86dc7ac2f489e60.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], (int, float, np.floating, np.integer)):
    rate = float(data['rate'])
    if not (np.isfinite(rate) and 0.0 <= rate <= 1.0):
        rate = min(max(rate if np.isfinite(rate) else 0.0, 0.0), 1.0)
    data['rate'] = rate
tensorflow.keras.layers.SpatialDropout1D(**data)