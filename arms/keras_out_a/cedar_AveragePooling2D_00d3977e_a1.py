import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling2D/00d3977e5bf51f05999588351f6d10ec7857edeb.p', 'rb'))

if 'pool_size' in data and data['pool_size'] is not None:
    pool_size = data['pool_size']
    if isinstance(pool_size, (list, tuple, np.ndarray)):
        data['pool_size'] = tuple(int(v) if int(v) > 0 else 1 for v in pool_size)
    else:
        pool_size = int(pool_size)
        data['pool_size'] = pool_size if pool_size > 0 else 1

tensorflow.keras.layers.AveragePooling2D(**data)