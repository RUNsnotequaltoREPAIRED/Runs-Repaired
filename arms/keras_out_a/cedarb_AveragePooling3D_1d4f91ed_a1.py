import pickle
import numpy as np
import tensorflow

try:
    data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling3D/1d4f91ed1d721b15ef9f9591b6e2d26c4dcc500f.p', 'rb'))
except Exception:
    data = {}

if not isinstance(data, dict):
    data = {}

if data.get('pool_size') is None:
    data['pool_size'] = (2, 2, 2)

tensorflow.keras.layers.AveragePooling3D(**data)