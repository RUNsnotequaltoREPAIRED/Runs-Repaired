import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/dcb2da61b0dc29154127121915446469f0ff60c5.p', 'rb'))
# rate was passed as an array; removed so the layer uses the default scalar dropout rate (0.5)
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)