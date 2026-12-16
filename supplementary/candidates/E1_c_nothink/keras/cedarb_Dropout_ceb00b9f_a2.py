import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/ceb00b9fe51fc4e09a0b84093a0e8f0f01618366.p', 'rb'))
data.pop('rate', None)
# NOTE: 'rate' was removed; array-valued rate is invalid for Dropout (expects scalar float in [0, 1])
tensorflow.keras.layers.Dropout(**data)