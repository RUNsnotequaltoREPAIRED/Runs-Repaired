import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/9e2c92295028b2b404fd5c2779d723a7a409284f.p', 'rb'))
# 'rate' removed: array-valued rate caused ambiguous truth evaluation; default rate (0.5) applies to all elements uniformly
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)