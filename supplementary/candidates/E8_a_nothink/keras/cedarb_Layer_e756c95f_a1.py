import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/e756c95f979506f67579ae03a214702a7f0ca171.p', 'rb'))
data = {k: (v if not isinstance(v, str) or k in ('name', 'dtype') else v) for k, v in data.items()}
tensorflow.keras.layers.Layer(**data)