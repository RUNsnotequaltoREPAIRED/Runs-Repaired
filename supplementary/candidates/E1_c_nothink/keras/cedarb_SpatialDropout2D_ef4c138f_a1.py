import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/ef4c138fe77285ed930e8f46dd7d9d9b2cfea3c8.p', 'rb'))
# NOTE: 'rate' was removed because it was an array; the layer will now use the default dropout rate of 0.0
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)