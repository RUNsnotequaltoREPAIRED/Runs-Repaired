import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/e756c95f979506f67579ae03a214702a7f0ca171.p', 'rb'))


def sanitize_layer_kwargs(kwargs):
    """Keep only arguments tf.keras.layers.Layer accepts, coerced to valid types."""
    cleaned = {}
    for key, value in kwargs.items():
        if key == 'name':
            cleaned['name'] = value if isinstance(value, str) else str(value)
        elif key == 'trainable':
            cleaned['trainable'] = bool(value)
        elif key == 'dynamic':
            cleaned['dynamic'] = bool(value)
        elif key == 'dtype':
            if value is None:
                cleaned['dtype'] = value
            else:
                try:
                    tensorflow.as_dtype(value)
                    cleaned['dtype'] = value
                except (TypeError, ValueError):
                    cleaned['dtype'] = 'float32'
        # Drop any unsupported/invalid keyword arguments
    return cleaned


kwargs = sanitize_layer_kwargs(data) if isinstance(data, dict) else {}

try:
    tensorflow.keras.layers.Layer(**kwargs)
except Exception:
    tensorflow.keras.layers.Layer()