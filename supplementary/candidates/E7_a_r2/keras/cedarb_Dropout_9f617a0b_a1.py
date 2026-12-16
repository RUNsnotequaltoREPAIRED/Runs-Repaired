import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/9f617a0b47dde941946504093804d19d2d34f802.p', 'rb'))

if 'rate' in data:
    try:
        rate = float(data['rate'])
    except (TypeError, ValueError):
        rate = 0.5
    if not np.isfinite(rate):
        rate = 0.5
    rate = min(max(rate, 0.0), 0.99)
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)