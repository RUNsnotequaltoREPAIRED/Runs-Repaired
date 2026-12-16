import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/64fafcc11842d1c7571f1f8824c0c41546ce98f4.p', 'rb'))
data.pop('rate', None)
# 'rate' removed: array-valued rate had no valid Dropout runtime semantics (must be a scalar float in [0,1])
tensorflow.keras.layers.Dropout(**data)