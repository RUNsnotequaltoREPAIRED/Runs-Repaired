import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Cropping1D/2e47ce811382a305516f5cf3ea6f647a3a08e014.p', 'rb'))


def _is_valid_cropping(c):
    if isinstance(c, (int, np.integer)):
        return c >= 0
    if isinstance(c, (tuple, list)) and len(c) == 2:
        return all(isinstance(v, (int, np.integer)) and v >= 0 for v in c)
    return False


if 'cropping' in data and not _is_valid_cropping(data['cropping']):
    data['cropping'] = (1, 1)

tensorflow.keras.layers.Cropping1D(**data)