import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/3cccdbfd45b71bec03c0d280e86dc7ac2f489e60.p', 'rb'))
# Note: `rate` was removed; the invalid non-float rate (3.61e+306) changed dropout probability semantics, so the layer now uses its default rate.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)