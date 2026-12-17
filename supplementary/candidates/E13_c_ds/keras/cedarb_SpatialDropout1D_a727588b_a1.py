import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a727588b70557da699d3d7f1c333ee32c82e75db.p', 'rb'))
if isinstance(data, dict):
    data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)