import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7fcf874a9eb29cf8dd930aad96366fdcccfba1cf.p', 'rb'))
# 'rate' removed: was an invalid empty list value, not a float in [0, 1]; default rate 0.0 (no dropout) is now used.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)