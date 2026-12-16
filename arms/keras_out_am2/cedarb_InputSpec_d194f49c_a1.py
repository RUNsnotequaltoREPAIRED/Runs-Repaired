import pickle
import numpy as np
import tensorflow

def sanitize(obj):
    if isinstance(obj, np.complexfloating):
        return int(obj.real)
    elif isinstance(obj, complex):
        return int(obj.real)
    elif isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        cleaned = [sanitize(item) for item in obj]
        if isinstance(obj, tuple):
            return tuple(cleaned)
        return cleaned
    elif isinstance(obj, np.ndarray):
        return np.array(sanitize(obj.tolist()))
    else:
        return obj

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.InputSpec/d194f49c8bdf7057d5389b355824d9c11758edfc.p', 'rb'))
data = sanitize(data)
tensorflow.keras.layers.InputSpec(**data)