import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/f7ffc1f6a3e817145157e81a45ad3b7fa540f8bd.p', 'rb'))

if 'rate' in data:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.5
    if (not np.isfinite(rate)) or rate < 0.0 or rate > 1.0:
        rate = 0.5
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)