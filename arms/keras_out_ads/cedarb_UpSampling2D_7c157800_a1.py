import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling2D/7c157800c4ba73e560f80b34da65f9a64068e1f1.p', 'rb'))

if 'size' in data:
    size = data['size']
    if isinstance(size, (tuple, list)) and len(size) == 2:
        data['size'] = tuple(abs(int(v)) for v in size)
    else:
        data['size'] = (2, 2)

tensorflow.keras.layers.UpSampling2D(**data)