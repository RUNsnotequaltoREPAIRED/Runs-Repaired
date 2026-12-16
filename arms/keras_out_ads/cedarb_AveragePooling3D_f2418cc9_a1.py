import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling3D/f2418cc965e09387108e6f57913aac1ea4d994eb.p', 'rb'))
if isinstance(data, dict):
    data = dict(data)
    data.setdefault('pool_size', (2, 2, 2))
tensorflow.keras.layers.AveragePooling3D(**data)