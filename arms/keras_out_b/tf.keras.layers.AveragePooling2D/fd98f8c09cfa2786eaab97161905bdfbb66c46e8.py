import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling2D/fd98f8c09cfa2786eaab97161905bdfbb66c46e8.p', 'rb'))
data.setdefault('pool_size', (2, 2))  # R-default: K2.3 default, required in K3
tensorflow.keras.layers.AveragePooling2D(**data)
