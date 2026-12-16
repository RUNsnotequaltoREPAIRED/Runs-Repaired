import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a59e594ad2e5501af5fdd85721c2cc3e53bde044.p', 'rb'))
# NOTE: 'rate' removed — it was an array, which violates the scalar rate semantics; layer uses default rate
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)