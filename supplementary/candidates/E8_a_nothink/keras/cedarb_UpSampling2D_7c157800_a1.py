import pickle
import numpy as np
import tensorflow

path = './tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/7c157800c4ba73e560f80b34da65f9a64068e1f1.p'
data = pickle.load(open(path, 'rb'))

def sanitize(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (tuple, list)):
        return type(obj)(sanitize(x) for x in obj)
    return obj

data = {k: sanitize(v) for k, v in data.items()}

if 'size' in data:
    size = data['size']
    if isinstance(size, (tuple, list)):
        data['size'] = tuple(max(1, s) for s in size)
    elif size is not None and size <= 0:
        data['size'] = 1

tensorflow.keras.layers.UpSampling2D(**data)