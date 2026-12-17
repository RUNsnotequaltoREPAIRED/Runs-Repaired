import pickle
import numpy as np
import tensorflow as tf

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/7c157800c4ba73e560f80b34da65f9a64068e1f1.p', 'rb'))
data.pop('size', None)
tf.keras.layers.UpSampling2D(**data)