import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a5ddc689419c9578ae64091e294e140853a095df.p', 'rb'))
# NOTE: array-valued 'rate' was removed; layer now uses the default rate=0 (no dropout) rather than a per-element rate.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)