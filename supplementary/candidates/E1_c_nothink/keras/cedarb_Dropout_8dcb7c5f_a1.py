import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/8dcb7c5fc41866a9c03706706090d8e72a36f900.p', 'rb'))
# Removed argument 'rate' (was []); Dropout will use default rate=0.5, which does not affect tensor layout.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)