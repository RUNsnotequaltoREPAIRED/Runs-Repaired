import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/1d7017b5641a75c0ea45c8231a570fc5400a88a3.p', 'rb'))
# The 'rate' argument was removed because it was an array, not a scalar; the layer now uses the default rate (0.5), which does not alter tensor layout semantics.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)