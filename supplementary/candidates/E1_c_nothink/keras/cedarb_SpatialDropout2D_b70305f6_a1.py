import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/b70305f6d912d1edce6974046f1b921db0268053.p', 'rb'))
# NOTE: 'rate' removed; SpatialDropout2D now uses its default rate (0.0), so no dropout is applied at runtime.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)