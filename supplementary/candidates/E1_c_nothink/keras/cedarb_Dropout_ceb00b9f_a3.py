import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/ceb00b9fe51fc4e09a0b84093a0e8f0f01618366.p', 'rb'))
# NOTE: 'rate' was removed from the original call; it was an array-valued rate, so the layer now uses the default dropout rate (0.0) for all downstream consumers.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)