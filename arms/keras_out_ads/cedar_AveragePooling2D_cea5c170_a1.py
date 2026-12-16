import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling2D/cea5c1706782e553820ded342571c7e789ffd968.p', 'rb'))
if isinstance(data, dict):
    data.setdefault('pool_size', (2, 2))
else:
    data = {'pool_size': (2, 2)}

tensorflow.keras.layers.AveragePooling2D(**data)