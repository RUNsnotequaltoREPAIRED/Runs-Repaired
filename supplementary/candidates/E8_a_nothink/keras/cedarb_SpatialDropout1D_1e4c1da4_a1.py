import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/1e4c1da44bf04de46df91fb5dc4c31f79e80d7b8.p', 'rb'))
if 'rate' in data:
    rate = float(data['rate'])
    if not np.isfinite(rate):
        rate = 0.5
    rate = min(max(rate, 0.0), 1.0)
    data['rate'] = rate
tensorflow.keras.layers.SpatialDropout1D(**data)