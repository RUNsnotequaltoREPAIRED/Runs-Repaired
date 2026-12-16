import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/e756c95f979506f67579ae03a214702a7f0ca171.p', 'rb'))
data.pop('dtype', None)
# dtype argument removed; layers default to float32 — downstream code relying on a different tensor dtype must set it explicitly after construction.
tensorflow.keras.layers.Layer(**data)