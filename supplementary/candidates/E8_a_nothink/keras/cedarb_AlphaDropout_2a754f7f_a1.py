import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/2a754f7ffd2be066903b8e9dd7aafb2e707abf0e.p', 'rb'))

def sanitize(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(sanitize(v) for v in x)
    return x

data = sanitize(data)
tensorflow.keras.layers.AlphaDropout(**data)