import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/b1c9145a848d698e3ce4919fef8ab0466266e47b.p', 'rb'))
# Removed 'rate' argument: it was an array, causing ambiguous truth value in rate validation; dropout rate is now the default 0.5.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)