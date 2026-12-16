import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/92f1a8ccbf218d7b16252dbb329fa4c9f750aa2e.p', 'rb'))
# The removed 'rate' argument was an ambiguous array; its removal means dropout rate defaults to 0.5.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)