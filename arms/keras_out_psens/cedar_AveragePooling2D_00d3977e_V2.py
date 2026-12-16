import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AveragePooling2D/00d3977e5bf51f05999588351f6d10ec7857edeb.p', 'rb'))
if data.get('pool_size') is not None:
    data['pool_size'] = tuple(int(v) if int(v) > 0 else 1 for v in np.atleast_1d(data['pool_size']))
tensorflow.keras.layers.AveragePooling2D(**data)