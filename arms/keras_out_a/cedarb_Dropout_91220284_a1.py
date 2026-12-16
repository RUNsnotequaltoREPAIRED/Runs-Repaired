import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/91220284222caa21b4c977ad508ad31ec745bf9a.p', 'rb'))
if 'rate' in data:
    rate = float(data['rate'])
    if np.isnan(rate) or np.isinf(rate):
        rate = 0.5
    elif rate < 0.0 or rate > 1.0:
        rate = rate % 1.0
    data['rate'] = float(rate)
tensorflow.keras.layers.Dropout(**data)