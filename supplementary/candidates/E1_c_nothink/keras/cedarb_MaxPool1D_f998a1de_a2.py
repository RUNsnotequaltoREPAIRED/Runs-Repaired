import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.MaxPool1D/f998a1deeab434ce1be6c0d9b65519f54b8f59b5.p', 'rb'))
data.pop('pool_size', None)  # pool_size removed: invalid negative value (-13) changed pooling extent semantics; default (2,2) now applies
tensorflow.keras.layers.MaxPool1D(**data)