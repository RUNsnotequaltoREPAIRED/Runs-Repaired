import pickle
import numpy as np
import tensorflow


data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/8dcb7c5fc41866a9c03706706090d8e72a36f900.p', 'rb'))


def _sanitize_rate(value, default=0.5):
    """Ensure the Dropout rate is a valid float between 0 and 1."""
    try:
        # Handle lists / tuples / arrays (e.g. an empty list like [])
        if isinstance(value, (list, tuple, np.ndarray)):
            if len(value) == 0:
                return default
            value = value[0]
        rate = float(value)
    except (TypeError, ValueError):
        return default
    # Reject NaN / inf / out-of-range values
    if not np.isfinite(rate) or rate < 0.0 or rate > 1.0:
        return default
    return rate


if 'rate' in data:
    data['rate'] = _sanitize_rate(data['rate'])
else:
    data['rate'] = 0.5

tensorflow.keras.layers.Dropout(**data)