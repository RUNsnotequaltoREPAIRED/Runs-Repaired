import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.InputSpec/74d8c0808be09f18737eb2bab7bca570d071c87e.p', 'rb'))


def sanitize(value):
    if isinstance(value, dict):
        return {k: sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(sanitize(v) for v in value)
    if isinstance(value, np.ndarray):
        return sanitize(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


data = sanitize(data)
tensorflow.keras.layers.InputSpec(**data)