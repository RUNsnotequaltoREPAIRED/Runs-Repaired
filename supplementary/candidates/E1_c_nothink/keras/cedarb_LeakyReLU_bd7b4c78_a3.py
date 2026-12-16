import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/bd7b4c78cbe641aca3fb2ba89dae80f47c2e652f.p', 'rb'))
# Removed 'negative_slope' (was negative); default slope of 0.3 now applies
data.pop('negative_slope', None)
tensorflow.keras.layers.LeakyReLU(**data)