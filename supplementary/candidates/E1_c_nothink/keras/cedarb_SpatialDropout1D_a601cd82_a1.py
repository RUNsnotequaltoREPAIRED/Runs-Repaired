import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a601cd82ddf6b076da22c4dccb613c213afce6c7.p', 'rb'))
# 'rate' removed: pickle carried an empty list instead of a float; layer now uses its default dropout rate
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)