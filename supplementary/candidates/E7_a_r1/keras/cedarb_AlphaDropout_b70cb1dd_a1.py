import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/b70cb1ddf1fbc0909f2b8371c0fbcc55033059db.p', 'rb'))

if 'seed' in data and data['seed'] is not None and not isinstance(data['seed'], (int, np.integer)):
    seed_arr = np.asarray(data['seed']).ravel()
    if seed_arr.size > 0:
        data['seed'] = int(seed_arr[0])
    else:
        data['seed'] = None

tensorflow.keras.layers.AlphaDropout(**data)