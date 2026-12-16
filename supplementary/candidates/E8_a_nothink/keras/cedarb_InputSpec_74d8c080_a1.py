import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.InputSpec/74d8c0808be09f18737eb2bab7bca570d071c87e.p', 'rb'))

def sanitize(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return [sanitize(i) for i in x.tolist()]
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(i) for i in x]
    return x

data = sanitize(data)
data = {k: v for k, v in data.items() if v is not None}
tensorflow.keras.layers.InputSpec(**data)