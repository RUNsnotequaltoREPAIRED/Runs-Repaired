import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/30fd696bdcda9f3a198c56a45624bdc8916bf0e6.p', 'rb'))
# 'rate' removed: it was an array, causing ambiguous truth-value evaluation; default rate=0.5 applies uniformly across all feature maps.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)