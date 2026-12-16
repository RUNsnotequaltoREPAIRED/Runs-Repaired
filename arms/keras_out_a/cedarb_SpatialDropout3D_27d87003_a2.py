import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/27d870038fd3c5c3aa23f6cbddd4e221f57d2a82.p', 'rb'))

if 'rate' in data and data['rate'] is not None:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.5
    if not np.isfinite(rate):
        rate = 0.5
    else:
        rate = min(max(rate, 0.0), 1.0)
    data['rate'] = rate
else:
    data['rate'] = 0.5

tensorflow.keras.layers.SpatialDropout3D(**data)