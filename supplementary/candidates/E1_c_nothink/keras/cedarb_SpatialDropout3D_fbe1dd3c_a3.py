import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/fbe1dd3c477d9e4390fded8a255ca301aae91e48.p', 'rb'))
# The 'rate' argument was removed: it contained an array rather than a scalar, so dropout rate semantics could not be preserved.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout3D(**data)