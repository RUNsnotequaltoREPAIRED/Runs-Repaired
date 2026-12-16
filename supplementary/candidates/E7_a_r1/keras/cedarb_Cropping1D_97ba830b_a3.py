import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Cropping1D/97ba830bb8525d5c0d84c53117719058417407e1.p', 'rb'))

if 'cropping' in data:
    c = data['cropping']
    if isinstance(c, (int, np.integer)):
        c = (int(c), int(c))
    elif isinstance(c, (list, tuple)):
        c = tuple(int(v) for v in c)
        if len(c) == 1:
            c = (c[0], c[0])
        elif len(c) != 2:
            c = (c[0] if len(c) > 0 else 0, c[1] if len(c) > 1 else 0)
    else:
        c = (0, 0)
    c = tuple(max(0, v) for v in c)
    data['cropping'] = c

tensorflow.keras.layers.Cropping1D(**data)