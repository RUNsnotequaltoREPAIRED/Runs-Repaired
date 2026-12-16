import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/9cc21be1c7f26daaee4648f9fb9c4cfdc945664d.p', 'rb'))
# NOTE: removed `name` argument; downstream users should not rely on a specific layer name being set.
data.pop('name', None)
tensorflow.keras.layers.Layer(**data)