import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.InputSpec/74d8c0808be09f18737eb2bab7bca570d071c87e.p', 'rb'))

def fix_value(v):
    if isinstance(v, np.ndarray):
        result = v.tolist()
        if isinstance(result, list):
            return tuple(fix_value(x) for x in result)
        return result
    elif isinstance(v, np.integer):
        return int(v)
    elif isinstance(v, (list, tuple)):
        return tuple(fix_value(x) for x in v)
    return v

for key in data:
    data[key] = fix_value(data[key])

tensorflow.keras.layers.InputSpec(**data)