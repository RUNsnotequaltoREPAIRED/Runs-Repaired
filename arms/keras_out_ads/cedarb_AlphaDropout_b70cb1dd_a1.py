import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/b70cb1ddf1fbc0909f2b8371c0fbcc55033059db.p', 'rb'))

if 'seed' in data:
    seed = data['seed']
    if seed is not None:
        if isinstance(seed, np.ndarray):
            if seed.size == 0:
                seed = None
            elif seed.size == 1:
                seed = int(seed.item())
            else:
                seed = int(seed.flat[0])
        elif isinstance(seed, (list, tuple)):
            if len(seed) == 0:
                seed = None
            else:
                seed = int(seed[0])
        else:
            try:
                seed = int(seed)
            except Exception:
                seed = None
        data['seed'] = seed

tensorflow.keras.layers.AlphaDropout(**data)