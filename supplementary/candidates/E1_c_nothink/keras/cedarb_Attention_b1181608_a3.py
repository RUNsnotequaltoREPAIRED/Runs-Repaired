import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/b1181608454321c6dc93a1fd451cdffa97c51a3b.p', 'rb'))
# 'causal' removed: Attention does not accept it; no time_major/layout semantics affected
tensorflow.keras.layers.Attention(**data)