import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/40a7a4297a82a1a1914e062becd6959483a19442.p', 'rb'))
tensorflow.keras.layers.Layer(**{k: v for k, v in data.items() if not isinstance(v, str)})