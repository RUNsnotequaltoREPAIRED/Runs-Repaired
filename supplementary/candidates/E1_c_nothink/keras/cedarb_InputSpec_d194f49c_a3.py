import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.InputSpec/d194f49c8bdf7057d5389b355824d9c11758edfc.p', 'rb'))
# NOTE: 'shape' entry contained invalid complex values; removed so default shape validation is used.
data.pop('shape', None)
tensorflow.keras.layers.InputSpec(**data)