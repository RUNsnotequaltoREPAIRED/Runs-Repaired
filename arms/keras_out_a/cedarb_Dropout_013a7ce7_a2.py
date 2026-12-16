import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/013a7ce7b5aa1717151db7200266594f26f0b4e0.p', 'rb'))
if 'seed' in data and data['seed'] is not None and not isinstance(data['seed'], int):
    seed_vals = np.asarray(data['seed']).reshape(-1)
    data['seed'] = int(seed_vals[0]) if seed_vals.size > 0 else None
tensorflow.keras.layers.Dropout(**data)