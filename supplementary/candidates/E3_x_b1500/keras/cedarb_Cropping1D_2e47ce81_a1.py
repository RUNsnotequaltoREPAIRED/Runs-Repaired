import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Cropping1D/2e47ce811382a305516f5cf3ea6f647a3a08e014.p', 'rb'))

# Sanitize the `cropping` argument so it satisfies Cropping1D's requirements:
# it must be a tuple of 2 non-negative integers.
if 'cropping' in data:
    cropping = data['cropping']
    if isinstance(cropping, (int, np.integer, float)):
        # Single value: convert to an int and mirror it into a 2-tuple.
        val = int(cropping)
        if val < 0:
            val = 0
        cropping = (val, val)
    elif isinstance(cropping, (tuple, list)):
        vals = []
        for c in cropping:
            if isinstance(c, (int, np.integer, float)):
                v = int(c)
                vals.append(v if v >= 0 else 0)
            else:
                vals.append(0)
        if len(vals) == 1:
            vals = [vals[0], vals[0]]
        cropping = tuple(vals[:2])
        if len(cropping) < 2:
            cropping = (cropping[0] if cropping else 0, 0)
    else:
        # Unknown/invalid type: fall back to a safe default.
        cropping = (1, 1)
    data['cropping'] = cropping

tensorflow.keras.layers.Cropping1D(**data)