import pickle
import numpy as np
import tensorflow

with open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/9bfef9d4e8cfd8580e712aaf71f54bc5b6f57c3c.p', 'rb') as f:
    data = pickle.load(f)

tensorflow.keras.layers.SpatialDropout1D(**data)