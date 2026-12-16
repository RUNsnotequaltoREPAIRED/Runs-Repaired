import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/69e05cf8f3bd95cbb1e10e7ecf4589e4d26ad99a.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.5
    if (not np.isfinite(rate)) or rate < 0.0 or rate > 1.0:
        rate = 0.5
    data['rate'] = rate
else:
    data['rate'] = 0.5

tensorflow.keras.layers.SpatialDropout2D(**data)