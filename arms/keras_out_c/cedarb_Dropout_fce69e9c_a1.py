import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/fce69e9c0c3a4d920c08bccb2709315e39c7403b.p', 'rb'))
# Removed out-of-range `rate` (1.9345746746708578e+38, must be within [0, 1]); Dropout now runs with the default rate=0.5 regularization strength.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)