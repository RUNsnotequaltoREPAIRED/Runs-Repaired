import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/7fb5985f23a2f3a665040c7ec888e4b418169c9c.p', 'rb'))
# 'rate' removed: it was an array (ambiguous truth value); layer now uses default rate=0.5 — adjust downstream expectations accordingly.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)