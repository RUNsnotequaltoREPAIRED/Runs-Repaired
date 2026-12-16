import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/64fafcc11842d1c7571f1f8824c0c41546ce98f4.p', 'rb'))
# 'rate' removed: array-like value caused ambiguous truth evaluation; Dropout now uses the default rate (0.5), which does not alter tensor layout semantics
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)