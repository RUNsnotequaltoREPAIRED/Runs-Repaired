import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/9e2c92295028b2b404fd5c2779d723a7a409284f.p', 'rb'))
# Note: removed 'rate' argument; Dropout now uses the default rate (0.5) since the original value was an array and not a valid scalar dropout rate.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)