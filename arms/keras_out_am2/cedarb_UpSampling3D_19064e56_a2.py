import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/19064e56e5fa5d81a9be98827126c8464061a737.p', 'rb'))
if 'size' in data:
    size = data['size']
    if isinstance(size, (tuple, list)):
        data['size'] = tuple(max(1, int(abs(v))) for v in size)
    else:
        data['size'] = max(1, int(abs(size)))
tensorflow.keras.layers.UpSampling3D(**data)