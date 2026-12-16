import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7fcf874a9eb29cf8dd930aad96366fdcccfba1cf.p', 'rb'))

rate = data.get('rate', None)
if rate is None or (hasattr(rate, 'size') and rate.size == 0):
    rate = 0.5
data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)