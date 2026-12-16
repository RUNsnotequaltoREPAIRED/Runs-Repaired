import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/9e2c92295028b2b404fd5c2779d723a7a409284f.p', 'rb'))

if 'seed' in data and data['seed'] is not None and not isinstance(data['seed'], int):
    seed_val = data['seed']
    if isinstance(seed_val, (list, tuple, np.ndarray)):
        flat = np.asarray(seed_val).ravel()
        data['seed'] = int(flat[0]) if flat.size else None
    else:
        data['seed'] = int(seed_val)

tensorflow.keras.layers.Dropout(**data)