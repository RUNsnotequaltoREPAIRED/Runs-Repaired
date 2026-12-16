import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/f0af127715bc158611d45bd800e7dea3b13d7303.p', 'rb'))

def sanitize(obj):
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(sanitize(v) for v in obj)
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, np.ndarray):
        if obj.size == 1:
            return obj.item()
        return sanitize(obj.tolist())
    return obj

data = sanitize(data)

seed = data.get('seed', None)
if seed is not None and not isinstance(seed, int):
    seed = int(np.asarray(seed).flatten()[0])
    data['seed'] = seed

tensorflow.keras.layers.AlphaDropout(**data)