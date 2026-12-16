import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/07f0603af1d8a8d86816d0ff3fd096c3bdc8c813.p', 'rb'))

if 'rate' in data:
    rate = float(data['rate'])
    if not np.isfinite(rate) or rate < 0.0 or rate > 1.0:
        rate = 0.5
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)