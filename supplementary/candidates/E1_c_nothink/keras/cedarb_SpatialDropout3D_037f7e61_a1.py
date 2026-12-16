import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/037f7e6104379241a61504dbfba7d53d7a96d52a.p', 'rb'))
# 'rate' removed: invalid value (not a float between 0 and 1); default dropout rate 0.0 now applies
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout3D(**data)