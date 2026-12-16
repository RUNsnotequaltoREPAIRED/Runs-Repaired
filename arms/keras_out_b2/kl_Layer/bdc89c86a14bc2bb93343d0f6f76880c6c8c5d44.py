import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/bdc89c86a14bc2bb93343d0f6f76880c6c8c5d44.p', 'rb'))
data.pop('dynamic', None)  # R-DEL-DYNAMIC: kwarg removed in K3 Layer (K2 default False)
tensorflow.keras.layers.Layer(**data)
