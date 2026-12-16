import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/9bfef9d4e8cfd8580e712aaf71f54bc5b6f57c3c.p', 'rb'))
# 'rate' was removed: it was an array, which Dropout's scalar range check (0 <= rate <= 1) cannot evaluate; layer now uses default rate=0.5
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)