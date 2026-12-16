import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/b1181608454321c6dc93a1fd451cdffa97c51a3b.p', 'rb'))
# 'causal' removed: it is not a valid argument for tf.keras.layers.Attention in this version
data.pop('causal', None)
tensorflow.keras.layers.Attention(**data)