import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/cf359c1a7efd7a028763cbe45549ecfb4d362df7.p', 'rb'))
# Removed invalid `rate` argument; Dropout will use default rate=0.5
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)