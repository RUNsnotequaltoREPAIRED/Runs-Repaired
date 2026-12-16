import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/a7fcbe0aed493318ffeb275431538c0d39452d51.p', 'rb'))
# The 'rate' argument was removed; Dropout now uses the default rate, so dropout probability semantics change from the originally specified array value.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)