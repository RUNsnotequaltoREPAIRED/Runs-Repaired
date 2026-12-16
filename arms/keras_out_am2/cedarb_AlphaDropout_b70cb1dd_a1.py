import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/b70cb1ddf1fbc0909f2b8371c0fbcc55033059db.p', 'rb'))
if 'seed' in data and isinstance(data['seed'], (np.ndarray, list)):
    data['seed'] = int(data['seed'][0]) if hasattr(data['seed'], '__getitem__') else int(data['seed'])
tensorflow.keras.layers.AlphaDropout(**data)