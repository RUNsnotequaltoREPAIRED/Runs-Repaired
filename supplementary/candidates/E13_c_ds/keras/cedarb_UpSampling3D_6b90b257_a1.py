import pickle
import numpy as np
import tensorflow as tf

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/6b90b257c044f4e5a6187587babfc5cceb71ef13.p', 'rb'))
data.pop('size', None)
tf.keras.layers.UpSampling3D(**data)