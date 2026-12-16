import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling2D/00d3977e5bf51f05999588351f6d10ec7857edeb.p', 'rb'))
if 'pool_size' in data:
    pool_size = data['pool_size']
    if isinstance(pool_size, (tuple, list)):
        data['pool_size'] = tuple(max(1, int(v)) for v in pool_size)
    else:
        data['pool_size'] = max(1, int(pool_size))
tensorflow.keras.layers.AveragePooling2D(**data)