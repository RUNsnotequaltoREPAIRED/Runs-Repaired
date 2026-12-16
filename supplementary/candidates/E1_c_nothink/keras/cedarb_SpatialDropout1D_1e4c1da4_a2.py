import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/1e4c1da44bf04de46df91fb5dc4c31f79e80d7b8.p', 'rb'))
# Removed invalid `rate` argument: extreme negative value not in [0, 1]; default rate semantics apply (uniform dropout rate over feature maps).
tensorflow.keras.layers.SpatialDropout1D(**{k: v for k, v in data.items() if k != 'rate'})