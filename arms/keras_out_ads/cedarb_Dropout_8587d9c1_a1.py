import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/8587d9c1ddf8fada6bb625947275753ed6034982.p', 'rb'))

if isinstance(data, dict) and 'rate' in data:
    r = data['rate']
    if isinstance(r, np.ndarray):
        r = r.item() if r.size == 1 else float(r.reshape(-1)[0])
    data['rate'] = float(r)

tensorflow.keras.layers.Dropout(**data)