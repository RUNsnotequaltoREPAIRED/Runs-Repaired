import pickle
import numpy as np
import tensorflow
# NOTE: 'rate' was removed because it was an array; Dropout now uses the default rate (0.5), and no time-major/layout semantics were affected.
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/fc444d6a68eacb25890327f43ad81f61334d3e23.p', 'rb'))
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)