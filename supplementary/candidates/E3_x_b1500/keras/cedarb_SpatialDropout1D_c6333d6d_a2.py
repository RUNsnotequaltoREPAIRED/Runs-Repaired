import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/c6333d6d577b486a48cd4ec4591f187187d49f6c.p', 'rb'))

rate = data.get('rate', None)
if isinstance(rate, (list, tuple, np.ndarray)):
    flattened = list(np.asarray(rate).ravel())
    rate = flattened[0] if len(flattened) > 0 else None
if rate is None:
    rate = 0.5
rate = float(rate)
if rate < 0.0:
    rate = 0.0
if rate > 1.0:
    rate = 1.0
data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)