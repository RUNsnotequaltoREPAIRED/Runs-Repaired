import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7c6c56e4060cecfb16e234f2a9b40fa2b43b48c7.p', 'rb'))

seed = data.get('seed', None)
if seed is not None:
    if isinstance(seed, (list, tuple, np.ndarray)):
        seed = int(np.asarray(seed).ravel()[0])
    else:
        seed = int(seed)
    data['seed'] = seed

tensorflow.keras.layers.Dropout(**data)