import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/c66e4d23d6b6b3f5bd2c6e4b4ad1ae79c9a206b0.p', 'rb'))

if 'seed' in data and data['seed'] is not None:
    seed = data['seed']
    if not isinstance(seed, int):
        arr = np.asarray(seed).ravel()
        data['seed'] = int(arr[0]) if arr.size > 0 else 0

tensorflow.keras.layers.AlphaDropout(**data)