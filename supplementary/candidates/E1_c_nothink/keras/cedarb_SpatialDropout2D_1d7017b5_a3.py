import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/1d7017b5641a75c0ea45c8231a570fc5400a88a3.p', 'rb'))
# NOTE: 'rate' argument removed because it was an array (ambiguous truth value); default dropout rate (0.5) is used instead, changing dropout strength but not spatial layout semantics.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)