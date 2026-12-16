import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7fcf874a9eb29cf8dd930aad96366fdcccfba1cf.p', 'rb'))
# Removed invalid `rate` argument ([] is not a float); Dropout uses default rate=0, no layout semantics affected.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)