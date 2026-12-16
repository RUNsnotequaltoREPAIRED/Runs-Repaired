import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/f508294bb8d5f662924bd9080759ffacf222c298.p', 'rb'))
# removed 'rate' argument: it was an array, causing ambiguous truth-value evaluation; default rate=0 is used
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)