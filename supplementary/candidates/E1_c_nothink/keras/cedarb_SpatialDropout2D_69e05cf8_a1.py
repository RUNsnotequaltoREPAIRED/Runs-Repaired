import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/69e05cf8f3bd95cbb1e10e7ecf4589e4d26ad99a.p', 'rb'))
# 'rate' was removed: it was an array, causing ambiguous truth-value evaluation in dropout rate validation
tensorflow.keras.layers.SpatialDropout2D(**{k: v for k, v in data.items() if k != 'rate'})