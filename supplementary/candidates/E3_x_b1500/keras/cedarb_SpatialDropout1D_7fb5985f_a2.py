import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/7fb5985f23a2f3a665040c7ec888e4b418169c9c.p', 'rb'))

rate = data.get('rate', None)
if rate is not None and np.ndim(rate) > 0:
    vals = np.asarray(rate, dtype=float).ravel()
    valid = vals[(vals >= 0) & (vals <= 1)]
    data['rate'] = float(valid[0]) if valid.size else 0.5
elif rate is not None and not (0 <= float(rate) <= 1):
    data['rate'] = min(max(float(rate), 0.0), 1.0)

tensorflow.keras.layers.SpatialDropout1D(**data)