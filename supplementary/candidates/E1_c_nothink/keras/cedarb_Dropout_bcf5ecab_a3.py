import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/bcf5ecab33a28035f399a7e03ff27bf916c37c52.p', 'rb'))
# Note: 'rate' argument removed because it was an array; Dropout now uses the default rate (0.5), which may alter the effective dropout strength.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)