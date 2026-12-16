import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/d55229497f960151a60279ac566181af4f89ea60.p', 'rb'))
# 'rate' was removed because it was an array (ambiguous truth value); default rate=0.5 now applies, so runtime dropout strength differs from the original array-specified intent.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)