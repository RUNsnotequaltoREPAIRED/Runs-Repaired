import pickle
import numpy
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/73b4ac9d4f0f0db0932b7138aab0e94e33bc6472.p', 'rb'))
# Removed empty 'rate' argument; default dropout rate (0) applies, so no features are dropped during training.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)