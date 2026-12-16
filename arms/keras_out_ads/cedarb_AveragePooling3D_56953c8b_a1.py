import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling3D/56953c8b561d12b8c68b37e22b4328826c7410b2.p', 'rb'))
if isinstance(data, dict):
    data.setdefault('pool_size', (2, 2, 2))
tensorflow.keras.layers.AveragePooling3D(**data)