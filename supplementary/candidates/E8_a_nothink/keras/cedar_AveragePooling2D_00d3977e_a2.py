import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling2D/00d3977e5bf51f05999588351f6d10ec7857edeb.p', 'rb'))
data = {k: v for k, v in data.items() if v is not None}
if 'pool_size' in data:
    ps = data['pool_size']
    ps = tuple(v if v > 0 else 1 for v in ps)
    data['pool_size'] = ps
tensorflow.keras.layers.AveragePooling2D(**data)