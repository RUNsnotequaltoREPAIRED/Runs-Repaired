import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/5cbbd7f1c2e5d86a6facbc3b45cee75210507393.p', 'rb'))
# The array-valued 'rate' argument was removed; the layer now uses its default scalar rate (0.5), so dropout strength no longer reflects the removed array values.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)