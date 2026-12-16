import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/f7ffc1f6a3e817145157e81a45ad3b7fa540f8bd.p', 'rb'))
if 'rate' in data:
    r = data['rate']
    if isinstance(r, (int, float, np.floating)) and np.isfinite(r):
        data['rate'] = min(max(float(r), 0.0), 1.0)
    else:
        data['rate'] = 0.5
tensorflow.keras.layers.SpatialDropout1D(**data)