import pickle
import numpy as np
import tensorflow
import tensorflow as tf
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/9d13354f6f576d0de606bb48886cf4e0ef74fb67.p', 'rb'))
data.pop('rate', None)
tf.keras.layers.SpatialDropout2D(**data)