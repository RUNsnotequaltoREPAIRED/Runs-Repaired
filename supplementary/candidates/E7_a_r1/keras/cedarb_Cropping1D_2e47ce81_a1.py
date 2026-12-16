import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Cropping1D/2e47ce811382a305516f5cf3ea6f647a3a08e014.p', 'rb'))

if 'cropping' in data and data['cropping'] is not None:
    c = data['cropping']
    if isinstance(c, (tuple, list)):
        data['cropping'] = tuple(
            int(abs(v)) if isinstance(v, (int, np.integer)) else 0 for v in c
        )
    elif isinstance(c, (int, np.integer)):
        data['cropping'] = int(abs(c))
    else:
        data['cropping'] = 0

tensorflow.keras.layers.Cropping1D(**data)