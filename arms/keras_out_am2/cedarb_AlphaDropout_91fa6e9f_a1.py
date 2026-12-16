import pickle
import numpy as np
import tensorflow

def convert_to_native(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, dict):
        return {k: convert_to_native(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return type(obj)(convert_to_native(v) for v in obj)
    return obj

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/91fa6e9fa9ae649139e586dd92dbf7c72a559d70.p', 'rb'))
data = convert_to_native(data)
tensorflow.keras.layers.AlphaDropout(**data)