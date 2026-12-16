import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/b70cb1ddf1fbc0909f2b8371c0fbcc55033059db.p', 'rb'))

if 'seed' in data:
    seed = data['seed']
    if seed is not None and not isinstance(seed, (int, np.integer)):
        try:
            data['seed'] = int(np.asarray(seed).ravel()[0])
        except Exception:
            data['seed'] = None

tensorflow.keras.layers.AlphaDropout(**data)