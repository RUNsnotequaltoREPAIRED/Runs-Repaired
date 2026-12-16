import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/ab1e4af4fa1b221dde3f26082a9037991d0f9c87.p', 'rb'))
if data.get('size') is not None:
    data['size'] = tuple(max(abs(int(v)), 1) for v in data['size'])
tensorflow.keras.layers.UpSampling2D(**data)