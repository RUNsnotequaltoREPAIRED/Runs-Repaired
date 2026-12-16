import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/fce69e9c0c3a4d920c08bccb2709315e39c7403b.p', 'rb'))
data.pop('rate', None)
# 'rate' removed: invalid float outside [0,1] in source data; dropout now uses default rate=0.5
tensorflow.keras.layers.Dropout(**data)