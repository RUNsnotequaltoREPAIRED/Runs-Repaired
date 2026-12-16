import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling2D/00d3977e5bf51f05999588351f6d10ec7857edeb.p', 'rb'))
if 'pool_size' in data and data['pool_size'] is not None:
    pool_size = list(data['pool_size'])
    data['pool_size'] = tuple(int(1) if (p is None or p <= 0) else int(p) for p in pool_size)
tensorflow.keras.layers.AveragePooling2D(**data)