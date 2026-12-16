import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/e57b97729b45490a72886f4000637dbef0e936b9.p', 'rb'))
# Removed the 'rate' argument: it contained an array, causing ambiguous truth-value evaluation; Dropout now uses its default rate=0.5.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)