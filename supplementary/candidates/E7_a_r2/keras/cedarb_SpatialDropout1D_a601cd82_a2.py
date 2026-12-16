import pickle
import numpy as np
import tensorflow
import tensorflow.keras

with open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a601cd82ddf6b076da22c4dccb613c213afce6c7.p', 'rb') as f:
    data = pickle.load(f)

tensorflow.keras.layers.SpatialDropout1D(**