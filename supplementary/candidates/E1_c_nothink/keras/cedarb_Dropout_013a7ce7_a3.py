import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/013a7ce7b5aa1717151db7200266594f26f0b4e0.p', 'rb'))
# Removed invalid argument `rate` (received non-float value []); default rate=0 implies no dropout applied.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)