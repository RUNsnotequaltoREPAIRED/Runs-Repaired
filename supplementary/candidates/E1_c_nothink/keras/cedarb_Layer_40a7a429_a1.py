import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/40a7a4297a82a1a1914e062becd6959483a19442.p', 'rb'))
data.pop('dtype', None)
# dtype removed: layers will default to float32; downstream code relying on a specific dtype must cast explicitly.
tensorflow.keras.layers.Layer(**data)