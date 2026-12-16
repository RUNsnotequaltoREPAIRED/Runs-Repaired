import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/120ff903b80797df9e11d28eee2abbd81dab4a54.p', 'rb'))
# The 'rate' argument was removed because it was an array, not a scalar float; downstream users must pass a scalar dropout rate.
tensorflow.keras.layers.SpatialDropout1D(**{k: v for k, v in data.items() if k != 'rate'})