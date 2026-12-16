import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/0d47a37b2cd950ab3d99c790ec9ef7fbcdf37ec7.p', 'rb'))

if 'rate' in data:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.5
    if not (0.0 <= rate <= 1.0):
        rate = rate - np.floor(rate) if rate > 1.0 else 0.5
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout3D(**data)