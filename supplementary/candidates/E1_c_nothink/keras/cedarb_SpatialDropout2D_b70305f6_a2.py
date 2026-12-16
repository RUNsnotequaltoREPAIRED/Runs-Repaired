import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/b70305f6d912d1edce6974046f1b921db0268053.p', 'rb'))
# 'rate' removed: pickled rate value was invalid (empty array); default rate semantics apply and no runtime layout was affected
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)