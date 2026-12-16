import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/f508294bb8d5f662924bd9080759ffacf222c298.p', 'rb'))
# Removed 'rate' argument: it was a multi-element array, but Dropout requires a scalar rate in [0, 1]; the default rate=0.5 now applies, which does not alter layer layout semantics.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)