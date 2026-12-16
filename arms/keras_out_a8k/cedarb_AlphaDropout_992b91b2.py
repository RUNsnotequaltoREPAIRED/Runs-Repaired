import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/992b91b299150a7495a9a6bd16647db33637dad4.p', 'rb'))

if 'seed' in data and data['seed'] is not None and not isinstance(data['seed'], (int, np.integer)):
    seed_arr = np.asarray(data['seed']).ravel()
    if seed_arr.size == 1:
        data['seed'] = int(seed_arr[0])
    else:
        data['seed'] = int.from_bytes(seed_arr.astype(np.uint8).tobytes(), byteorder='big')

tensorflow.keras.layers.AlphaDropout(**data)