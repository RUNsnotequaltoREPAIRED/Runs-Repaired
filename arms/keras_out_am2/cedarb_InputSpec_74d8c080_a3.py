import pickle
import numpy as np
import tensorflow

def convert_to_native(obj):
    if isinstance(obj, np.ndarray):
        return tuple(convert_to_native(x) for x in obj.tolist())
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, dict):
        return {k: convert_to_native(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        converted = [convert_to_native(x) for x in obj]
        return type(obj)(converted) if isinstance(obj, tuple) else converted
    return obj

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.InputSpec/74d8c0808be09f18737eb2bab7bca570d071c87e.p', 'rb'))
data = convert_to_native(data)
tensorflow.keras.layers.InputSpec(**data)