import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/c9f7cf6334a5425bacddcc89660e3b654df2f8ca.p', 'rb'))
# `name` removed: invalid name string (contained `/` and invalid characters); layer will use an auto-generated name instead.
data.pop('name', None)
tensorflow.keras.layers.Layer(**data)