import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/fc444d6a68eacb25890327f43ad81f61334d3e23.p', 'rb'))
if 'rate' in data:
    rate = data['rate']
    if rate is None or not np.isscalar(rate) or not np.isfinite(rate) or rate < 0 or rate >= 1:
        rate = 0.5
    data['rate'] = float(rate)
tensorflow.keras.layers.Dropout(**data)