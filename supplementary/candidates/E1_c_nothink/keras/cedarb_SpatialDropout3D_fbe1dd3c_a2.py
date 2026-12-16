import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/fbe1dd3c477d9e4390fded8a255ca301aae91e48.p', 'rb'))
# Removed 'rate' argument: it was a non-scalar array which cannot be interpreted as a dropout probability; default rate will be used.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout3D(**data)