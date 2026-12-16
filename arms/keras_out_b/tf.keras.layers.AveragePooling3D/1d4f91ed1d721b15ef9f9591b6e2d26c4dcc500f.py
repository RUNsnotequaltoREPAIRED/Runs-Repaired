import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling3D/1d4f91ed1d721b15ef9f9591b6e2d26c4dcc500f.p', 'rb'))
data.setdefault('pool_size', (2, 2, 2))  # R-default: K2.3 default, required in K3
tensorflow.keras.layers.AveragePooling3D(**data)
