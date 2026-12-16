import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/c397a1dfc5297fbd87b7d8b1c3ebff6fab67de22.p', 'rb'))
# 'name' argument removed: default layer naming/auto-naming is used instead of the provided string name
data.pop('name', None)
tensorflow.keras.layers.Layer(**data)