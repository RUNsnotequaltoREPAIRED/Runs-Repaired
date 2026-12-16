import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/98b47f6cb00fb3463c42a0d9121dde0f66b0a622.p', 'rb'))

if 'size' in data and data['size'] is not None:
    size = data['size']
    if isinstance(size, (tuple, list, np.ndarray)):
        data['size'] = tuple(max(1, abs(int(v))) for v in size)
    else:
        data['size'] = max(1, abs(int(size)))

tensorflow.keras.layers.UpSampling3D(**data)