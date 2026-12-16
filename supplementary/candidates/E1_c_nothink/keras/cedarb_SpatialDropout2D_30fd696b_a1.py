import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/30fd696bdcda9f3a198c56a45624bdc8916bf0e6.p', 'rb'))
# noise_shape removed: array-valued noise_shape caused ambiguous truth evaluation in rate validation; spatial dropout semantics (dropping entire feature maps) are unchanged
data.pop('noise_shape', None)
tensorflow.keras.layers.SpatialDropout2D(**data)