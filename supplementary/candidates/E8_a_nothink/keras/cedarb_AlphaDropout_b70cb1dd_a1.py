import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/b70cb1ddf1fbc0909f2b8371c0fbcc55033059db.p', 'rb'))
if 'seed' in data and data['seed'] is not None:
    s = data['seed']
    if isinstance(s, (list, tuple, np.ndarray)):
        data['seed'] = int(np.asarray(s).ravel()[0])
tensorflow.keras.layers.AlphaDropout(**data)