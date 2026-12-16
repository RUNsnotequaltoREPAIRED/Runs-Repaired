import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/b70cb1ddf1fbc0909f2b8371c0fbcc55033059db.p', 'rb'))

seed = data.get('seed', None)
if seed is not None:
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        seed = int(np.asarray(seed).reshape(-1)[0])
    data['seed'] = seed

tensorflow.keras.layers.AlphaDropout(**data)