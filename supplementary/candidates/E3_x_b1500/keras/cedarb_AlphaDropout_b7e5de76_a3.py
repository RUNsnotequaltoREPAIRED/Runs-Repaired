import pickle
import numpy as np
import tensorflow

path = './tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/b7e5de765231679a1a630732ecffd7b1942bfaef.p'
data = pickle.load(open(path, 'rb'))

seed = data.get('seed', None)
if isinstance(seed, (list, tuple, np.ndarray)):
    flat = np.asarray(seed).reshape(-1)
    if flat.size == 1:
        data['seed'] = int(flat[0])
    else:
        data['seed'] = None
elif isinstance(seed, np.integer):
    data['seed'] = int(seed)
elif seed is not None and not isinstance(seed, int):
    data['seed'] = None

tensorflow.keras.layers.AlphaDropout(**data)